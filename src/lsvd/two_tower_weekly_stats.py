"""T-1 quality features from the existing training event columns."""

import numpy as np
import torch


def weekly_candidates(gather, rows, weeks, device):
    weeks = torch.as_tensor(weeks).cpu().numpy()
    unique, counts = np.unique(weeks, return_counts=True)
    order = np.argsort(weeks, kind='stable')
    groups = np.split(order, np.cumsum(counts)[:-1])
    return (gather(rows[None, :], device, weeks=unique[:, None]),
            tuple(torch.as_tensor(group, device=device) for group in groups))


class WeeklyStats:
    def __init__(self, catalog, columns, device='cpu'):
        seen = np.asarray(catalog.columns['train_count']) > 0
        item_index = np.zeros(len(seen), dtype=np.int32)
        item_index[seen] = np.arange(1, seen.sum() + 1, dtype=np.int32)
        self.item_index = torch.as_tensor(item_index, device=device)
        item_count = int(seen.sum()) + 1
        author_count = catalog.author_count
        self.include_week0 = catalog.config.weekly_stats_include_week0
        offset = int(self.include_week0)
        item_features = 4 + int(catalog.config.stats_presence_flag)
        # One compact FP16 snapshot per week, with a zero row for unknown IDs.
        # Snapshot slot 0 is empty, so week k goes in slot k + 1 when week 0 participates.
        self.item = torch.zeros((25 + offset, item_count, item_features), dtype=torch.float16, device=device)
        self.author = torch.zeros((25 + offset, author_count, 4), dtype=torch.float16, device=device)
        item_totals = np.zeros((3, item_count), dtype=np.float64)
        author_totals = np.zeros((3, author_count), dtype=np.float64)

        catalog_rows = columns.get('catalog_row')
        for week in range(1 - offset, 25):
            in_week = columns['week'] == week
            rows = (catalog.rows(columns['item'][in_week]) if catalog_rows is None
                    else catalog_rows[in_week])
            main = columns['main'][in_week]
            # The third bit in the foundation's feedback mask is quick_skip.
            quick_skip = (columns['feedback'][in_week] >> 2) & 1
            ratio = columns['ratio'][in_week]
            self._snapshot(self.item[week + offset], item_totals, item_index[rows], main, quick_skip)
            self._snapshot(self.author[week + offset], author_totals, catalog.author_index[rows],
                           main, ratio)

    @staticmethod
    def _snapshot(destination, totals, index, main, quality):
        exposures, positives, quality_sum = totals
        exposures += np.bincount(index, minlength=len(exposures))
        positives += np.bincount(index, weights=main, minlength=len(positives))
        quality_sum += np.bincount(index, weights=quality, minlength=len(quality_sum))
        # One zero-valued pseudo-exposure shrinks rates and keeps missing values zero.
        denominator = exposures + 1
        values = np.empty(destination.shape, dtype=np.float16)
        values[:, 0] = np.log1p(exposures)
        values[:, 1] = np.log1p(positives)
        values[:, 2] = positives / denominator
        values[:, 3] = quality_sum / denominator
        if values.shape[1] == 5:
            values[:, 4] = exposures > 0
        values[0] = 0
        destination.copy_(torch.from_numpy(values))

    def features(self, rows, authors, weeks):
        weeks = torch.as_tensor(weeks, device=rows.device).long()
        # Always query the prefix ending before the target week.
        prefix = weeks if self.include_week0 else (weeks - 1).clamp_min(0)
        return dict(item_stats=self.item[prefix, self.item_index[rows].long()],
                    author_stats=self.author[prefix, authors.long()])
