"""
基礎幾何元件
"""
import numpy as np
from dataclasses import dataclass, field
from enum import IntEnum


class ElementType(IntEnum):
    LINE2 = 1      # 2-node line
    TRI3 = 2       # 3-node triangle (CST)
    QUAD4 = 3      # 4-node quad
    TET4 = 4       # 4-node tetrahedron
    HEX8 = 5       # 8-node hexahedron
    TRI6 = 6       # 6-node triangle (LST)
    QUAD8 = 7      # 8-node quad (serendipity)
    BEAM2 = 8      # 2-node Euler-Bernoulli beam


NODES_PER_ELEMENT: dict[ElementType, int] = {
    ElementType.LINE2: 2,
    ElementType.TRI3: 3,
    ElementType.QUAD4: 4,
    ElementType.TET4: 4,
    ElementType.HEX8: 8,
    ElementType.TRI6: 6,
    ElementType.QUAD8: 8,
    ElementType.BEAM2: 2,
}
