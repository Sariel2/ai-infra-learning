import math
import unittest
from types import SimpleNamespace

import shard_step as step


class Shards(unittest.TestCase):
    def test_ids_and_gradients(self):
        for n in step.RANKS:
            ids = [step.batch(r, n) for r in range(n)]
            self.assertEqual(sorted(sum(ids, [])), list(range(64)))
            a = 1.
            for target, (loss, grad, next_a) in zip(step.TARGETS, step.expected()):
                losses = []
                grads = [0.] * 8
                for batch in ids:
                    for i in batch:
                        x = i % 4 + 1
                        hidden = a*x
                        err = a*hidden - target*x
                        losses.append(err**2 / 2)
                        grads[i//8] += err*hidden / len(batch) / n
                self.assertAlmostEqual(sum(losses)/64, loss)
                for item in grads:
                    self.assertAlmostEqual(item, grad)
                a = next_a

    def test_second_step_uses_history(self):
        first, second = step.expected()
        self.assertAlmostEqual(first[2], 1.1)
        self.assertGreater(second[1], 0.)
        self.assertAlmostEqual(second[2], 1.1069811)
        self.assertGreater(second[2], first[2])

    def test_adam_hides_gradient_scaling(self):
        a, m, v = 1., 0., 0.
        for i, (loss, g, _) in enumerate(step.expected(), 1):
            wrong = 8*g
            m, v = .9*m+.1*wrong, .999*v+.001*wrong**2
            a -= .1*(m/(1-.9**i))/(math.sqrt(v/(1-.999**i))+step.EPS)
            step.check_rows([[loss, a, 0.]], i)
            with self.assertRaisesRegex(ValueError, "梯度"):
                step.check_gradients([0., abs(wrong-g)])
        self.assertEqual(step.check_gradients([0., 1e-8]),1e-8)
        for bad in [[], [math.nan], [math.inf]]:
            with self.assertRaises(ValueError):
                step.check_gradients(bad)

    def test_not_always_one_eighth(self):
        self.assertEqual(step.owner_states(8, [64, 64]), [64,64,0,0,0,0,0,0])
        self.assertEqual(step.owner_states(2, [4,8,1,5]), [9,9])
        for n in step.RANKS:
            self.assertEqual(sum(step.owner_states(n, [i for i in range(1,10)])), 45)

    def test_bytes(self):
        self.assertEqual([round(v,2) for v in step.budget(8)], [104.31,35.86,24.45,13.04])
        self.assertEqual(step.budget(4, 2**31), [32,14,11,8])
        self.assertEqual(step.budget(1, 2**30), [16]*4)

    def test_bad_shapes(self):
        for fn, args in [(step.budget,(8,17)),(step.owner_states,(8,[0])),(step.batch,(-1,2)),
                         (step.batch,(8,8)),(step.config,(4,8)),(step.budget,(0,))]:
            with self.assertRaises(ValueError):
                fn(*args)

    def test_all_ranks_checked(self):
        loss, _, a = step.expected()[0]
        row = [loss, a, 0.]
        self.assertEqual(step.check_rows([row, row],1), (loss,0.))
        for bad in ([loss, a+1, 0], [loss,a,math.nan], [loss,a,.1], [0,a,0], [loss]):
            with self.assertRaises(ValueError):
                step.check_rows([row,bad], 1)

    def test_ds_settings(self):
        for n in step.RANKS:
            for stage in (1,2,3):
                cfg = step.config(stage,n)
                self.assertEqual(cfg['train_micro_batch_size_per_gpu']*n,64)
                self.assertFalse(cfg['fp16']['enabled'] or cfg['bf16']['enabled'])
                z = cfg['zero_optimization']
                self.assertEqual(z['stage'],stage)
                self.assertEqual(z.get('stage3_param_persistence_threshold'),0 if stage == 3 else None)

    def test_stay_on_this_host(self):
        args = SimpleNamespace(mode='ddp', ranks=2, cpu=True)
        env = dict(WORLD_SIZE='2',LOCAL_WORLD_SIZE='2',RANK='1',LOCAL_RANK='1')
        self.assertEqual(step.launch_rank(args,env),1)
        for key in env:
            with self.assertRaises(ValueError):
                step.launch_rank(args,dict(env,**{key:'4'}))
        args.mode='fsdp'
        with self.assertRaises(ValueError):
            step.launch_rank(args,env)


if __name__ == "__main__":
    unittest.main()
