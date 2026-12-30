"""REQ-04: observe runner-visible CPUs without asserting host topology.

Import performs no hardware observation. hardware() does not set affinity;
the existing runner applies the returned build/search CPU lists. Optional
sysfs fields describe only guest-visible observations, not host mappings.
"""

import os
from pathlib import Path


def hardware():
    """Return the existing hardware ABI under the amended REQ-04 policy.

    Missing/unreadable optional topology fields are None, with exception
    types recorded in each entry's observation_errors mapping. Required
    cpuinfo/load observations retain their existing error behavior.
    """
    allowed = sorted(os.sched_getaffinity(0))
    if not allowed:
        raise RuntimeError('REQ-04: empty affinity')

    topology = []
    fields = (
        ('package', 'physical_package_id'),
        ('core', 'core_id'),
        ('thread_siblings', 'thread_siblings_list'),
    )
    for cpu in allowed:
        base = Path('/sys/devices/system/cpu/cpu%d/topology' % cpu)
        item = {'cpu': cpu}
        errors = {}
        for key, filename in fields:
            try:
                item[key] = (base / filename).read_text(encoding='utf-8').strip()
            except (OSError, UnicodeError) as exc:
                item[key] = None
                errors[key] = type(exc).__name__
        if errors:
            item['observation_errors'] = errors
        topology.append(item)

    return {
        'cpuinfo': Path('/proc/cpuinfo').read_text(encoding='utf-8'),
        'allowed_affinity': allowed,
        'topology': topology,
        'build_affinity': allowed[:8],
        'search_affinity': [allowed[0]],
        'exclusive_host_claim': False,
        'loadavg_before': os.getloadavg(),
        'physical_core_identity_observed': False,
    }
