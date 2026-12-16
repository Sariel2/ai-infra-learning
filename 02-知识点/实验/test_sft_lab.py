"""Unit and local CPU checks for K14. No model snapshots or accelerator required."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import sft_compare as compare
import sft_lab as lab
import finetune

try:
    import torch
except ImportError:
    torch = None


class TestSFT(unittest.TestCase):
    def test_shared_derivative(self):
        loss,p,de,dw=lab.tied()
        self.assertAlmostEqual(loss,1.4076059644)
        self.assertAlmostEqual(sum(p),1)
        for mat,gs in [(lab.E,de),(lab.W,dw)]:
            for i,row in enumerate(mat):
                for j,_ in enumerate(row):
                    def f(delta):
                        data=list(map(list,mat))
                        data[i][j]+=delta
                        return (lab.tied(e=data) if mat is lab.E else lab.tied(w=data))[0]
                    self.assertAlmostEqual(gs[i][j], (f(1e-5)-f(-1e-5))/2e-5,places=7)

    def test_b_probability(self):
        old,p,de,dw=lab.tied()
        new,q,*_=lab.tied(lab.move(lab.E,de,.1), lab.move(lab.W,dw,.1))
        self.assertLess(new,old)
        self.assertGreater(q[2],p[2])
        self.assertGreater(q[0],q[1])
        self.assertAlmostEqual(q[1],.327532129)

    def test_nf4(self):
        row=[.8,-.6,.2,-.3]+[0.]*60
        self.assertEqual([lab.NF4.index(min(lab.NF4,key=lambda v: abs(v-x/.8))) for x in row[:4]],
                         [15,1,10,3])
        self.assertAlmostEqual(lab.dot(lab.nf4(row),[1,1,0,.75]),.006095,places=5)
        self.assertEqual(lab.nf4([0.]*64),[0.]*64)
        for bad in [[1.], [math.inf]*64]:
            with self.assertRaises(ValueError):
                lab.nf4(bad)

    def test_memory(self):
        n=151936*896 + 24*(2*896**2+2*128*896+896+2*128+3*4864*896+2*896)+896
        self.assertEqual(n,compare.TOTAL)
        self.assertEqual([round(b/2**20,2) for b in lab.state_bytes()], [7538.34,950.54,703.88])
        with self.assertRaises(ValueError):
            lab.state_bytes(100,8,112)

    def test_inputs(self):
        x,y=lab.tiny_batch()
        self.assertEqual(len(x),64)
        self.assertEqual(x[0],[7,1,3,4,6])
        self.assertEqual(x[1],[7,2,3,5,6])
        self.assertEqual(y[0],[-100]*3+[4,6])
        self.assertEqual(sum(t!=-100 for row in y for t in row),compare.TARGETS)

    def test_schedule(self):
        for n in (1,2,4,8):
            groups=compare.plan(n)
            self.assertEqual([len(row) for row in groups],[32//n]*n)
            self.assertEqual(sorted(i for row in groups for m in row for i in m),list(range(64)))
        with self.assertRaises(ValueError):
            compare.plan(3)

    def test_changing_samples(self):
        self.assertEqual(compare.compare_predictions([True,False,True],[True,True,False]),
                         dict(fixed=[1],lost=[2]))
        with self.assertRaises(ValueError):
            compare.compare_predictions([True],[])

    def test_local_cli_only(self):
        for opt in ([],["--test"],["--mode","lora"],["--live","--mode","qlora"],
                    ["--live","--gpu","A100","--cards","2","--mode","full","--model","none","--check","none"]):
            p=subprocess.run([sys.executable,"-BS",compare.__file__]+opt,text=True,capture_output=True)
            self.assertEqual(p.returncode,2 if opt else 0)
            self.assertNotIn("Traceback",p.stderr)
            if not opt:
                self.assertIn("targets 128",p.stdout)

    def test_mixed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(finetune,"FILES",{}):
            p=Path(tmp)
            for f in ("adapter_config.json","chat_template.jinja","special_tokens_map.json","added_tokens.json"):
                (p/f).touch()
                with self.assertRaisesRegex(ValueError,"固定快照"):
                    finetune.verify_snapshot(p)
                (p/f).unlink()

    def test_record_guard(self):
        for mode in compare.MODES:
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)
                files=(["config.json","model.safetensors"] if mode=="full" else
                       ["adapter_config.json","adapter_model.safetensors"])
                for f in files:
                    (p/f).write_text("local")
                r=dict(revision=finetune.REVISION,mode=mode,hashes=compare.snapshot(p,mode))
                (p/"metrics.json").write_text(json.dumps(r))
                self.assertEqual(compare.verify(p,mode),r)
                with self.assertRaises(ValueError):
                    compare.verify(p,"lora" if mode=="full" else "full")
                (p/files[-1]).write_text("changed")
                with self.assertRaises(ValueError):
                    compare.verify(p,mode)

    def test_quant_record(self):
        class Linear4bit:
            compute_dtype="torch.float32"
            compute_type_is_set=True
            weight=SimpleNamespace(quant_state=SimpleNamespace(quant_type="nf4",nested=True))
        mods=[Linear4bit() for _ in range(168)]
        model=SimpleNamespace(modules=lambda:mods,get_input_embeddings=lambda:SimpleNamespace(weight=SimpleNamespace(dtype="torch.float32")))
        with patch.dict(sys.modules,{"bitsandbytes.nn":SimpleNamespace(Linear4bit=Linear4bit)}):
            self.assertEqual(compare.quantization_record(model)["layer_compute"],{"torch.float32":168})
            mods.pop()
            with self.assertRaises(ValueError):
                compare.quantization_record(model)

    def test_config(self):
        opts=compare.nf4_options()
        self.assertTrue(opts["load_in_4bit"] and opts["bnb_4bit_use_double_quant"])
        self.assertEqual(opts["bnb_4bit_quant_type"],"nf4")


@unittest.skipUnless(torch is not None, "PyTorch仅用于可选CPU核对")
class TestSFTTorch(unittest.TestCase):
    def test_autograd(self):
        e=torch.tensor(lab.E,dtype=torch.double,requires_grad=True)
        w=torch.tensor(lab.W,dtype=torch.double,requires_grad=True)
        loss=-(e@(w@e[0])).log_softmax(0)[1]
        loss.backward()
        for p,g in zip((e,w),lab.tied()[2:]):
            self.assertTrue(torch.allclose(p.grad,torch.tensor(g,dtype=p.dtype),atol=1e-12,rtol=0))

    def test_causal_and_target_mask(self):
        torch.set_num_threads(1)
        x=torch.tensor([[7,1,3,4,6],[7,1,3,5,6]])
        for mode in ("full","lora","nf4-demo"):
            logits=lab.tiny_net(torch,mode)(x)
            self.assertTrue(torch.equal(logits[0,:3],logits[1,:3]))

    def test_first_updates(self):
        x=torch.tensor(lab.tiny_batch()[0][:2])
        torch.set_num_threads(1)
        self.assertTrue(torch.equal(lab.tiny_net(torch,"full")(x),lab.tiny_net(torch,"lora")(x)))
        for m in ("full","lora","nf4-demo"):
            size,rows=lab.train_cpu(torch,m,steps=2)
            self.assertEqual(size,256 if m=="full" else 64)
            self.assertLess(rows[2]["loss"],rows[0]["loss"])
            if m!="full":
                self.assertEqual(rows[0]["norm_a"],0)
                self.assertGreater(rows[0]["norm_b"],0)
                self.assertGreater(rows[1]["norm_a"],0)

    def test_partition_equivalence(self):
        for mode in ("full","lora","nf4-demo"):
            rows=[lab.train_cpu(torch,mode,steps=2,partitions=n)[1] for n in (1,2,4,8)]
            for r in rows:
                self.assertAlmostEqual(r[-1]["loss"],rows[0][-1]["loss"],places=11)

    def test_unforced_decoding(self):
        class Dummy:
            def eval(self):
                pass
            def __call__(self,input_ids,use_cache):
                seen.append(input_ids[0].tolist())
                logits=torch.zeros((1,1,8))
                logits[0,0,next(ids)]=3
                return SimpleNamespace(logits=logits)
        seen=[]
        ids=iter([4,6,4,6,5,0,6,6])
        rows=[([7],[k,6],None) for k in (4,5,5,4)]
        d=compare.decode(torch,Dummy(),rows,"cpu")
        self.assertEqual(seen,[[7],[7,4],[7],[7,4],[7],[7,5],[7],[7,6]])
        self.assertEqual((d["first"],d["formatted"],d["exact"]),(2,2,1))
        self.assertEqual(d["margin"],[3.,-3.,3.,-3.])


if __name__=="__main__":
    unittest.main()
