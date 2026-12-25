"""Cached maps/depth must get a unique name per image (stems repeat in MVTec AD and the corruption suite)."""
from pathlib import Path

import numpy as np

from src.run_utils import cached_file, file_key


def test_same_stem_different_folders_get_different_keys():
    a = file_key("mvtec_ad/bottle/test/broken_large/000.png")
    b = file_key("mvtec_ad/bottle/test/contamination/000.png")
    c = file_key("mvtec_ad_corrupt/glare/bottle/test/broken_large/000.png")
    assert len({a, b, c}) == 3
    assert "/" not in a and "\\" not in a


def test_reading_falls_back_to_old_stem_name(tmp_path: Path):
    old = tmp_path / "000_regular.npy"
    np.save(old, np.zeros(1))
    assert cached_file(tmp_path, "can/test_public/good/000_regular.png") == old
    assert cached_file(tmp_path, "can/test_public/good/000_regular.png", for_writing=True).name == \
        "can__test_public__good__000_regular.npy"
