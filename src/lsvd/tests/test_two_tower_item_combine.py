from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from lsvd.two_tower import ItemTower, TowerConfig


def item_features():
    return dict(content=torch.randn(1, 2, 64), id_index=torch.tensor([[1, 2]]),
                author_index=torch.ones(1, 2, dtype=torch.long),
                duration_bucket=torch.ones(1, 2, dtype=torch.long),
                rank_bucket=torch.tensor([[3, 4]]), author_stats=torch.ones(2, 2, 4),
                item_stats=torch.ones(2, 2, 4))


def test_default_item_sum_matches_previous_formula():
    config = TowerConfig(dim=8, use_rank=True, use_weekly_stats=True, cross_layers=1)
    tower = ItemTower(config, id_count=3, author_count=2).eval()
    features = item_features()
    for cold in (False, True):
        rank = features['rank_bucket']
        item_stats = features['item_stats']
        if cold:
            rank = torch.zeros_like(rank)
            item_stats = torch.zeros_like(item_stats)
        x = (tower.content(features['content']) + tower.authors(features['author_index'])
             + tower.durations(features['duration_bucket']))
        x = x + tower.ids(features['id_index']) * (not cold)
        x = x + tower.ranks(rank)
        x = x + tower.author_stats(features['author_stats'])
        x = x + tower.item_stats(item_stats)
        expected = F.normalize(tower.output(x * tower.cross[0](x) + x).float(), dim=-1)
        torch.testing.assert_close(tower(features, cold=cold), expected, rtol=0, atol=0)
    assert 'item_combine' not in config.to_dict()


@pytest.mark.parametrize('cross_layers', [0, 1])
def test_concat_preserves_blocks_and_masks_before_projection(cross_layers):
    config = TowerConfig(dim=8, item_combine='concat', use_rank=True, use_weekly_stats=True,
                         cross_layers=cross_layers, id_dropout=.5, stats_dropout=.5)
    tower = ItemTower(config, id_count=3, author_count=2)
    features = item_features()
    draws = [torch.tensor([[.25, .75]]), torch.tensor([[.75, .25], [.75, .75]])]
    with patch.object(tower.combine, 'forward', wraps=tower.combine.forward) as combine, \
         patch('torch.rand', side_effect=draws):
        warm = tower(features)
        cold = tower(features, cold=True)
    assert warm.shape == cold.shape == (2, 2, config.dim)
    warm_blocks, cold_blocks = (call.args[0].detach().split(config.dim, dim=-1)
                                for call in combine.call_args_list)
    for index, project, field in ((0, tower.content, 'content'), (2, tower.authors, 'author_index'),
                                  (3, tower.durations, 'duration_bucket'),
                                  (4, tower.author_stats, 'author_stats')):
        expected = project(features[field]).expand_as(warm)
        torch.testing.assert_close(warm_blocks[index], expected)
        torch.testing.assert_close(cold_blocks[index], expected)
    torch.testing.assert_close(warm_blocks[1][:, 1], tower.ids(features['id_index'][0, 1]).expand(2, -1))
    assert torch.count_nonzero(warm_blocks[1][:, 0]) == torch.count_nonzero(cold_blocks[1]) == 0
    stats = torch.zeros_like(features['item_stats'])
    stats[1, 1] = 1
    torch.testing.assert_close(warm_blocks[5], tower.item_stats(stats))
    assert torch.count_nonzero(cold_blocks[5]) == 0
    torch.testing.assert_close(warm_blocks[6], tower.ranks(torch.tensor([0, 4])).expand_as(warm))
    torch.testing.assert_close(cold_blocks[6], tower.ranks(torch.tensor(0)).expand_as(cold))
    assert config.to_dict()['item_combine'] == 'concat'
