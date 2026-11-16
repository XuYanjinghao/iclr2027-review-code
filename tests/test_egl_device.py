import pytest
from dex_runtime.egl_device import mapping_from_pci


def test_different_egl_and_nvidia_order_match_by_pci_not_index():
    physical=[dict(index=0,pci='00000000:23:00.0'),dict(index=4,pci='00000000:A1:00.0'),dict(index=5,pci='00000000:E1:00.0')]
    egl=[dict(index=5,pci='0000:a1:00.0'),dict(index=3,pci='0000:e1:00.0'),dict(index=2,pci='0000:23:00.0')]
    assert mapping_from_pci(physical,egl)=={0:2,4:5,5:3}
    with pytest.raises(RuntimeError):mapping_from_pci(physical,egl[:2])
    with pytest.raises(RuntimeError):mapping_from_pci(physical,[dict(row,index=0) for row in egl])
