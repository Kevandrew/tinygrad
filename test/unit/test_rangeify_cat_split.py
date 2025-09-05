import unittest
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import UOp, Ops, AxisType
from tinygrad.schedule.rangeify import split_cat_where


class TestRangeifyCatSplit(unittest.TestCase):
  def test_add_valid_preserves_dims_and_merges(self):
    # base tensor with 2 dims to exercise multi-dim index
    base = UOp.const(dtypes.float32, 0, shape=(2, 3))
    r0 = UOp.range(2, 0, AxisType.LOOP)
    r1 = UOp.range(3, 1, AxisType.LOOP)
    old_valid = (r0 >= UOp.const(dtypes.int, 0))
    idx = base.index(r0, r1, old_valid)

    # WHERE condition that is not a parseable (j>=s)&(j<e) interval -> fallback path
    cond = r0.eq(UOp.const(dtypes.int, 1))
    aval = UOp.const(dtypes.float32, 5)
    val = cond.where(aval, UOp.const(dtypes.float32, 0))

    st = idx.store(val, r0, r1)
    out = split_cat_where(st)
    assert out is not None and out.op is Ops.SINK and len(out.src) == 1
    new_store = out.src[0]
    self.assertEqual(new_store.op, Ops.STORE)
    new_idx = new_store.src[0]
    # Must preserve 2 dims and add/merge valid => len(src) == base_dims + 2
    self.assertEqual(len(new_idx.src), 4)
    self.assertIs(new_idx.src[1], r0)
    self.assertIs(new_idx.src[2], r1)
    new_valid = new_idx.src[3]
    # new_valid should AND the existing valid and the new cond
    self.assertEqual(new_valid.op, Ops.AND)
    tops = set(new_valid.toposort())
    self.assertIn(old_valid, tops)
    self.assertIn(cond, tops)

  def test_interval_split_creates_fresh_range_and_preserves_axistype(self):
    base = UOp.const(dtypes.float32, 0, shape=(10,))
    j = UOp.range(10, 0, AxisType.LOOP)
    idx = base.index(j)
    s, e = 2, 7
    cond = (j >= UOp.const(dtypes.int, s)) & (j < UOp.const(dtypes.int, e))
    aval = UOp.const(dtypes.float32, 3)
    val = cond.where(aval, UOp.const(dtypes.float32, 0))
    st = idx.store(val, j)
    out = split_cat_where(st)
    assert out is not None and out.op is Ops.SINK and len(out.src) == 1
    new_store = out.src[0]
    # the first (and only) range should be replaced with a fresh range of size e-s and same axistype
    new_rng = new_store.src[2]
    self.assertEqual(new_rng.op, Ops.RANGE)
    self.assertEqual(int(new_rng.src[0]), e - s)
    self.assertEqual(new_rng.arg[-1], j.arg[-1])


if __name__ == "__main__":
  unittest.main()
