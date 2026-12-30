"""REQ-04: verify the build-to-search transition and lock search affinity.

A synchronized seccomp filter forbids affinity changes in all worker threads;
new threads and processes inherit the filter and one-CPU affinity. Existing
subprocesses must be absent at the transition. This bounds search CPUs, not
the number of OS tasks. Build allocation remains a cooperative reservation.
"""
import os
import ctypes
import errno
import platform


def lock_affinity():
    machine = platform.machine()
    if machine == 'x86_64':
        arch, seccomp, setaffinity = 0xC000003E, 317, 203
    elif machine in {'aarch64', 'arm64'}:
        arch, seccomp, setaffinity = 0xC00000B7, 277, 122
    else:
        raise RuntimeError('Unsupported seccomp architecture')
    class Filter(ctypes.Structure):
        _fields_ = [('code', ctypes.c_ushort), ('jt', ctypes.c_ubyte),
                    ('jf', ctypes.c_ubyte), ('k', ctypes.c_uint32)]
    class Program(ctypes.Structure):
        _fields_ = [('len', ctypes.c_ushort), ('filter', ctypes.POINTER(Filter))]
    instructions = [
        (0x20, 0, 0, 4), (0x15, 1, 0, arch), (0x06, 0, 0, 0x80000000),
        (0x20, 0, 0, 0), (0x54, 0, 0, 0x3FFFFFFF), (0x15, 0, 1, setaffinity),
        (0x06, 0, 0, 0x00050000 | errno.EPERM), (0x06, 0, 0, 0x7FFF0000),
    ]
    filters = (Filter * len(instructions))(*(Filter(*x) for x in instructions))
    program = Program(len(instructions), filters)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'no_new_privs')
    if libc.syscall(seccomp, 1, 1, ctypes.byref(program)) != 0:
        raise OSError(ctypes.get_errno(), 'seccomp TSYNC')


class AffinityError(RuntimeError):
    """REQ-04: fail-closed affinity transition or verification failure."""


def _integers(value, label, minimum, nonempty=True):
    if type(value) is not list or (nonempty and not value):
        raise AffinityError('REQ-04: invalid ' + label)
    if any(type(x) is not int or x < minimum for x in value):
        raise AffinityError('REQ-04: invalid ' + label)
    if len(value) != len(set(value)):
        raise AffinityError('REQ-04: duplicate ' + label)
    return list(value)


def _cpus(value):
    cpus = _integers(value, 'CPU list', 0)
    if len(cpus) != 1:
        raise AffinityError('REQ-04: search requires exactly one logical CPU')
    return cpus


def apply_worker_affinity(request):
    """REQ-04: pin this worker's parent-observed TIDs, main native thread first.

    Only the trusted parent supplies TIDs. Vanished non-main TIDs are recorded,
    not retried. All other OS failures fail the operation. No timing or reward
    is returned, and no worker filesystem enumeration is used.
    """
    if type(request) is not dict or request.get('op') != 'pin_search':
        raise AffinityError('REQ-04: invalid affinity request')
    cpus = _cpus(request.get('cpus'))
    tids = _integers(request.get('tids'), 'TID list', 1)
    leader = os.getpid()
    if leader not in tids:
        raise AffinityError('REQ-04: missing worker main native thread')
    try:
        allowed = os.sched_getaffinity(leader)
    except OSError as exc:
        raise AffinityError('REQ-04: cannot read current worker affinity') from exc
    if cpus[0] not in allowed:
        raise AffinityError('REQ-04: requested CPU is not currently allowed')

    applied, gone = [], []
    ordered = [leader] + [tid for tid in tids if tid != leader]
    for tid in ordered:
        try:
            os.sched_setaffinity(tid, cpus)
        except ProcessLookupError as exc:
            if tid == leader:
                raise AffinityError('REQ-04: worker main native thread vanished') from exc
            gone.append(tid)
        except OSError as exc:
            raise AffinityError('REQ-04: worker affinity application failed') from exc
        else:
            applied.append(tid)
    lock_affinity()
    return {'ok': True, 'op': 'pin_search', 'cpus': cpus,
            'applied': applied, 'gone': gone, 'affinity_locked': True}


def _observation(worker, observe, leader):
    try:
        observation = observe(worker)
    except Exception as exc:
        raise AffinityError('REQ-04: parent affinity observation failed') from exc
    if (type(observation) is not dict
            or type(observation.get('process_status')) is not dict
            or type(observation.get('threads')) is not list
            or not observation['threads']):
        raise AffinityError('REQ-04: malformed or empty parent observation')
    affinities = {}
    for thread in observation['threads']:
        if type(thread) is not dict:
            raise AffinityError('REQ-04: malformed parent thread observation')
        tid = thread.get('tid')
        if type(tid) is not int or tid <= 0 or tid in affinities:
            raise AffinityError('REQ-04: invalid observed TID')
        affinities[tid] = _integers(thread.get('affinity'), 'observed affinity', 0)
    if leader not in affinities:
        raise AffinityError('REQ-04: parent observation missing worker leader')
    return observation, affinities


def _acknowledgement(response, cpus, tids, leader):
    if (type(response) is not dict or response.get('ok') is not True
            or response.get('op') != 'pin_search' or response.get('affinity_locked') is not True):
        raise AffinityError('REQ-04: worker affinity acknowledgement failed')
    if _cpus(response.get('cpus')) != cpus:
        raise AffinityError('REQ-04: worker acknowledged different CPU')
    applied = _integers(response.get('applied'), 'applied TIDs', 1)
    gone = _integers(response.get('gone'), 'gone TIDs', 1, nonempty=False)
    if (leader not in applied or set(applied) & set(gone)
            or set(applied) | set(gone) != set(tids)):
        raise AffinityError('REQ-04: incomplete worker affinity acknowledgement')


def pin_search(worker, cpus, observe):
    """REQ-04: one request followed by an independent all-current-thread reread.

    Return the actual final parent observation unchanged. No retry, sleep,
    parent-side affinity write, or fallback is attempted. The caller converts
    AffinityError into its existing infrastructure-failure classification.
    """
    cpus = _cpus(cpus)
    try:
        leader = worker.process.pid
    except Exception as exc:
        raise AffinityError('REQ-04: unavailable worker PID') from exc
    if type(leader) is not int or leader <= 0:
        raise AffinityError('REQ-04: invalid worker PID')
    _, before = _observation(worker, observe, leader)
    if cpus[0] not in before[leader]:
        raise AffinityError('REQ-04: requested CPU outside observed leader affinity')
    tids = [leader] + sorted(tid for tid in before if tid != leader)
    try:
        response = worker.json({'op': 'pin_search', 'tids': tids, 'cpus': cpus})
    except Exception as exc:
        raise AffinityError('REQ-04: worker affinity request failed') from exc
    _acknowledgement(response, cpus, tids, leader)
    observation, after = _observation(worker, observe, leader)
    # Includes threads created after the initial observation, not just sent TIDs.
    if any(affinity != cpus for affinity in after.values()):
        raise AffinityError('REQ-04: independently observed search affinity mismatch')
    return observation
