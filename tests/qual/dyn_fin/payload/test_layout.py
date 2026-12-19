"""Exact fine3 layout metadata. No full-model allocation."""

import os

from ops.qual.dyn_sim.fin_payload import (
    FREEZE, RETAIN_CAP, layout_inventory, measure_pair8_contract, pair8_contract, rss_peak,
)


def test_layout_matches_freeze_and_specs():
    before = rss_peak()
    inventory = layout_inventory()
    delta = rss_peak() - before
    assert inventory['shape_id'] == FREEZE['shape_id']
    assert inventory['layer_counts'] == {'moe': 22, 'eda': 12, 'swa': 6, 'msa': 4}
    assert inventory['launch_sequence_length'] == 4096
    assert inventory['allocated_full_model'] is False
    assert inventory['masters_nbytes'] > 1_000_000_000
    assert delta < 200_000_000
    embed = next(row for row in inventory['tensors'] if row['name'] == 'embed.weight')
    assert embed['dtype'] == 'float32'
    assert embed['shape'] == [FREEZE['vocab_size'], FREEZE['d_model']]
    assert embed['nbytes'] == FREEZE['vocab_size'] * FREEZE['d_model'] * 4
    assert inventory['ternary_pair8_bytes'] == pair8_contract(inventory['ternary_int8_bytes'])
    assert inventory['ternary_pair8_bytes'] < inventory['ternary_int8_bytes']
    assert inventory['factor_replica_fp32_bytes'] < inventory['masters_nbytes']
    assert inventory['masters_nbytes'] > RETAIN_CAP


def test_pair8_contract_comes_from_the_codec_not_a_linear_formula():
    measured = measure_pair8_contract()
    assert measured['codec'] == 't24pair'
    assert measured['one_group_packed'] == pair8_contract(8)
    assert measured['two_group_packed'] == pair8_contract(16)
    assert measured['two_group_packed'] != 2 * measured['one_group_packed']
    assert measured['linear_extrapolation_rejected'] is True
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
