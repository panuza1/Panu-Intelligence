from itertools import product
import random
import unittest

from stage7b.counting import parse, count


LOOP = """from itertools import product
def run():
    n = 0
    for u,v in product(range(0, 2**3+1), repeat=2):
        if (u**2+v) % 11 == 4:
            n += 1
    return n
ANSWER = run() % 10
"""


class Counting(unittest.TestCase):
    def test_independent_small_enumeration(self):
        rng = random.Random(709)
        for _ in range(200):
            lo, size, terms = rng.randrange(4),rng.randrange(1,7),rng.randrange(2,5)
            powers = [rng.randrange(1,6) for i in range(terms)]
            m = rng.randrange(1,22)
            target = rng.randrange(m)
            observed = count(lo,lo+size,powers,m,target,1000)
            expected = sum(sum(x**p for x,p in zip(r,powers))%m==target
                           for r in product(range(lo,lo+size),repeat=terms))
            self.assertEqual(observed["count"],expected)
            self.assertEqual(observed["answer"],expected%1000)

    def test_parse(self):
        self.assertEqual(parse(LOOP),dict(lo=0,stop=9,powers=[2,1],modulus=11,target=4,output=10))
        for old, new in [("u**2+v","u**2+u"), ("n += 1","n += 2"), ("repeat=2","repeat=3"),
                         ("return n","return n+1"), ("11","0"), ("2**3","2**11"), ("v)","u*v)"),
                         ("==","!="), ("run():","run(x=1):"), ("+v", "+v**8"), ("def run", "@f\ndef run")]:
            with self.assertRaises(ValueError):
                parse(LOOP.replace(old,new))
