# Categorical feature codebook

Adapted from OGB features.py at revision 61e9784ca76edeaa6e259ba0f836099608ff0586; see LICENSE.OGB.txt. Every value is a zero-based lookup index. These are not raw atomic numbers, charges, bond orders, or continuous measurements. In particular node column 0 code 5 means atomic number 6, and node column 3 code 5 means formal charge zero.

## Node columns, in order

| Column | Meaning | Lookup values in index order |
|---:|---|---|
| 0 | atomic number | integers 1 through 118, followed by 'misc' (code 118) |
| 1 | chirality | CHI_UNSPECIFIED, CHI_TETRAHEDRAL_CW, CHI_TETRAHEDRAL_CCW, CHI_OTHER, misc |
| 2 | total degree | 0,1,2,3,4,5,6,7,8,9,10,misc |
| 3 | formal charge | -5,-4,-3,-2,-1,0,1,2,3,4,5,misc |
| 4 | total hydrogen count | 0,1,2,3,4,5,6,7,8,misc |
| 5 | radical electron count | 0,1,2,3,4,misc |
| 6 | hybridization | SP,SP2,SP3,SP3D,SP3D2,misc |
| 7 | aromatic | False,True |
| 8 | in ring | False,True |

Node cardinalities are [119,5,12,12,10,6,6,2,2].

## Edge columns, in order

| Column | Meaning | Lookup values in index order |
|---:|---|---|
| 0 | bond type | SINGLE,DOUBLE,TRIPLE,AROMATIC,misc |
| 1 | bond stereo | STEREONONE,STEREOZ,STEREOE,STEREOCIS,STEREOTRANS,STEREOANY |
| 2 | conjugated | False,True |

Edge cardinalities are [5,6,2]. The source safe_index helper maps an unrecognized lookup value to the final index where that helper is used; the two Boolean fields use direct lookup. This table describes the source encoding, not a requirement to reject unseen integers at inference. Algorithms must handle unseen categorical values inductively. Expanded inverse records have identical edge attributes; reversing an edge does not reinterpret these codes.
