"""Pool complete weeks of each user's training history before the short window."""

import numpy as np
import torch


class WeeklyHistorySummary:
    def __init__(self, columns, offsets, catalog):
        self.columns = columns
        self.catalog = catalog
        weeks = columns['week']
        # The foundation orders each user's rows by (week, ordinal).
        boundary = np.empty(len(weeks) + 1, dtype=bool)
        boundary[1:-1] = weeks[1:] != weeks[:-1]
        boundary[offsets] = True
        self.starts = np.flatnonzero(boundary)
        self.user_first = np.searchsorted(self.starts, offsets[:-1])
        self.weeks = weeks[self.starts[:-1]]
        self.means = np.empty((len(self.weeks), 74), dtype=np.float32)
        first = 0
        while first < len(self.weeks):
            # Reduce whole weeks together while bounding the content gather.
            stop = np.searchsorted(self.starts, self.starts[first] + 65536)
            stop = min(stop, len(self.weeks))
            bounds = self.starts[first:stop + 1]
            values = self.event_values(bounds[0], bounds[-1])
            sums = np.add.reduceat(values, bounds[:-1] - bounds[0], axis=0)
            self.means[first:stop] = sums / np.diff(bounds)[:, None]
            first = stop

    def event_values(self, start, end):
        rows = slice(start, end)
        if 'catalog_row' in self.columns:
            items = self.columns['catalog_row'][rows]
        else:
            items = self.catalog.rows(self.columns['item'][rows])
        values = np.empty((end - start, 74), dtype=np.float32)
        values[:, :64] = self.catalog.columns['content'][items]
        values[:, 64:73] = (self.columns['feedback'][rows, None] >> np.arange(9)) & 1
        values[:, 73] = self.columns['ratio'][rows]
        return values

    def batch(self, users, cutoffs, reference_weeks, blocks, device):
        """Include only weekly blocks ending at or before the short-window starts."""
        first = self.user_first[users]
        end = np.searchsorted(self.starts, cutoffs, side='right') - 1
        count = np.minimum(end - first, blocks)
        width = count.max(initial=0)
        slots = np.arange(width)
        valid = slots < count[:, None]
        selected = ((end - count)[:, None] + slots)[valid]
        features = np.zeros((len(users), width, 75), dtype=np.float32)
        gaps = np.zeros((len(users), width), dtype=np.int64)
        features[valid, :74] = self.means[selected]
        features[valid, 74] = np.log1p(self.starts[selected + 1] - self.starts[selected])
        references = np.asarray(reference_weeks, dtype=np.int64)[:, None]
        weeks = self.weeks[selected].astype(np.int64)
        gaps[valid] = np.clip(np.broadcast_to(references, valid.shape)[valid] - weeks, 0, 26) + 1
        return dict(summary_features=torch.as_tensor(features, device=device),
                    summary_gap=torch.as_tensor(gaps, device=device))
