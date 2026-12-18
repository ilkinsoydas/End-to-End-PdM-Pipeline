"""Deterministic inner validation within each development fold."""
ENGINES = (2, 5, 10, 16, 18, 20)


def split_engines(windows, pool, outer, fold, *, window_size, stride):
    """Check window spacing and keep the next engine for early stopping."""
    if not 1 <= fold <= len(ENGINES):
        raise ValueError("Invalid development fold")
    assert {w.unit for w in windows} == set(ENGINES)
    last = {}
    for w in windows:
        assert w.end_row - w.start_row == window_size
        key = (w.unit, w.cycle)
        if key in last:
            assert w.start_row - last[key] == stride
        last[key] = w.start_row

    inner_id = ENGINES[fold % len(ENGINES)]
    inner = [w for w in pool if w.unit == inner_id]
    train = [w for w in pool if w.unit != inner_id]
    train_ids = set(ENGINES) - {inner_id, ENGINES[fold - 1]}
    assert len(train_ids) == 4
    assert {w.unit for w in train} == train_ids
    assert {w.unit for w in inner} == {inner_id}
    assert {w.unit for w in outer} == {ENGINES[fold - 1]}
    assert len(train) + len(inner) + len(outer) == len(windows)
    return train, inner, outer
