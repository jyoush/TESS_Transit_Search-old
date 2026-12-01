from analysis.toi266.other_data import new_sectors


def test_new_sectors_leaves_out_the_ones_already_used():
    assert new_sectors([3, 30, 97, 97, 107, 108]) == []
    assert new_sectors([108, 135, 3, 120, 120]) == [120, 135]
