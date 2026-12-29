import ast, contextlib, importlib.util, json, os, pathlib, subprocess, sys, tempfile, types, unittest
from unittest.mock import patch
HERE=pathlib.Path(__file__).resolve().parent
BASE=HERE.parent.parent

def import_asr():
    spec=importlib.util.spec_from_file_location('asr_test_candidate',BASE/'src/koeflux_colab/asr.py')
    mod=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'torch':types.ModuleType('torch'),'numpy':types.ModuleType('numpy')}):
        spec.loader.exec_module(mod)
    return mod

asr=import_asr()

def original_catalog():
    nb=json.loads((BASE/'notebooks/archive/Whisper_Cohere_Unified_legacy_2026.12.29.ipynb').read_text(encoding='utf8'))
    orig=''.join(nb['cells'][4]['source'])
    mod=types.ModuleType('legacy')
    with patch.dict(sys.modules,{'torch':types.ModuleType('torch'),'numpy':types.ModuleType('numpy')}):
        exec(compile(orig,'legacy','exec'),mod.__dict__)
    return mod

class FakeTensor:
    def __init__(self,dtype='float16',dev='cuda',idx=0,ok=True):
        self.dtype=dtype; self.device=types.SimpleNamespace(type=dev,index=idx); self.ok=ok
    def __matmul__(self,other): return self
    def detach(self): return self
    def cpu(self): return self
    def __eq__(self,other): return self
    def all(self): return self
    def item(self): return self.ok

class FakeCuda:
    def __init__(self, available=True, bf16=False, index=0):
        self.available=available; self.bf16=bf16; self.index=index
    def is_available(self): return self.available
    def current_device(self): return self.index
    def get_device_capability(self,*args): return (8,0) if self.bf16 else (7,5)
    def is_bf16_supported(self,including_emulation): return self.bf16
    def device(self,index): return contextlib.nullcontext()

class FakeTorch:
    float16='float16'; float32='float32'; bfloat16='bfloat16'
    def __init__(self,available=True,bf16=False,index=0,wrong=False):
        self.cuda=FakeCuda(available,bf16,index); self.wrong=wrong
    def inference_mode(self): return contextlib.nullcontext()
    def ones(self,shape,dtype,device): return FakeTensor(dtype, 'cpu' if self.wrong else 'cuda',self.cuda.index)

class TestASR(unittest.TestCase):
    def test_catalog_and_embedded_worker_preservation(self):
        orig=original_catalog()
        self.assertEqual(len(asr.ASR_PRESETS),20)
        for name in ('ASR_PRESETS','EXPANDED_BACKENDS','SPEECHCPP_MODELS','KITSUNE_PRESETS','EXPANDED_GRANITE_NEMO_PRESETS','HAAS_FAST_WORKER_SOURCE','_EXPANDED_NEMO_WORKER'):
            self.assertEqual(getattr(asr,name),getattr(orig,name),name)
        for name in ('_haas_settings','_validate_expanded','load_engine','transcribe_media','torch'):
            self.assertTrue(hasattr(asr,name))
    def test_t4_probe(self):
        with patch.object(asr,'torch',FakeTorch()):
            self.assertEqual(asr._probe_cuda('float16'),0)
            self.assertEqual(asr._probe_cuda('float32'),0)
            with self.assertRaisesRegex(RuntimeError,'BF16'): asr._probe_cuda('bfloat16')
    def test_bf16_and_actual_device_probe(self):
        with patch.object(asr,'torch',FakeTorch(bf16=True,index=1)):
            self.assertEqual(asr._probe_cuda('bfloat16'),1)
        with patch.object(asr,'torch',FakeTorch(wrong=True)):
            with self.assertRaisesRegex(RuntimeError,'mismatch'): asr._probe_cuda('float16')
    def test_no_implicit_cpu(self):
        with patch.object(asr,'torch',FakeTorch(available=False)):
            with self.assertRaisesRegex(RuntimeError,'no automatic CPU'): asr._probe_cuda('float16')
            cfg={'model_preset':'haas-ja-v1.5-int8','allow_cpu':'false'}
            with self.assertRaises(ValueError): asr._haas_settings(cfg)
            cfg['allow_cpu']=True
            self.assertEqual(asr._haas_settings(cfg),('cpu','int8'))
            with self.assertRaises(RuntimeError): asr._haas_settings({'model_preset':'haas-ja-v1.5','allow_cpu':True})
    def test_model_parameters_and_buffers(self):
        with patch.object(asr,'torch',FakeTorch(index=1)):
            dev=lambda t,i:types.SimpleNamespace(device=types.SimpleNamespace(type=t,index=i))
            model=types.SimpleNamespace(parameters=lambda:[dev('cuda',1)],buffers=lambda:[dev('cuda',1)])
            asr._verify_torch_model_device(model,'cuda')
            model.buffers=lambda:[dev('cpu',None)]
            with self.assertRaisesRegex(RuntimeError,'buffer'): asr._verify_torch_model_device(model,'cuda')
    def test_ct2_resolved_precision_and_device(self):
        ct=types.ModuleType('ctranslate2'); ct.get_supported_compute_types=lambda d,i:{'int8','int8_float16'}
        fw=types.ModuleType('faster_whisper');
        def fake(model_id,device,device_index,compute_type):
            return types.SimpleNamespace(model=types.SimpleNamespace(device=device,device_index=[device_index],compute_type='int8_float32'))
        fw.WhisperModel=fake
        with patch.object(asr,'torch',FakeTorch(index=1)),patch.dict(sys.modules,{'ctranslate2':ct,'faster_whisper':fw}):
            cfg={'model_preset':'whisper-large-v3','precision':'int8'}
            result=asr.load_engine(cfg)
            self.assertEqual(result['precision'],'int8_float32')
            self.assertTrue(result['warnings'])
            with self.assertRaisesRegex(RuntimeError,'mismatch'): asr.load_engine(dict(cfg,precision='int8_float16'))
    def test_git_archive_tracked_only(self):
        class FileLock:
            def __init__(self,*a,**kw): pass
            def __enter__(self): return self
            def __exit__(self,*a): pass
        filelock=types.ModuleType('filelock'); filelock.FileLock=FileLock
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'filelock':filelock}):
            root=pathlib.Path(tmp); checkout=root/'src'; checkout.mkdir()
            def git(*args): return subprocess.check_output(['git','-C',str(checkout),*args],text=True).strip()
            git('init','-q'); git('config','user.email','fixture@example.test'); git('config','user.name','Fixture')
            package=checkout/'ondevice/onnx'; package.mkdir(parents=True)
            (package.parent/'__init__.py').write_text(''); (package/'__init__.py').write_text('')
            (package/'run.py').write_text('class OnnxTranscriber:\n    value = "tracked"\n')
            git('add','.'); git('commit','-qm','fixture'); rev=git('rev-parse','HEAD')
            bare=root/'cache/runners'/rev; bare.parent.mkdir(parents=True)
            subprocess.run(['git','clone','-q','--bare',str(checkout),str(bare)],check=True)
            (package/'run.py').write_text('raise RuntimeError("untrusted")\n')
            (bare/'ondevice').mkdir(); (bare/'ondevice/__init__.py').write_text('raise RuntimeError("untrusted")\n')
            with patch.object(asr,'HAAS_RELEASE',rev):
                try:
                    cls=asr._load_haas_runner(root/'cache'); self.assertEqual(cls.value,'tracked')
                    self.assertIs(asr._load_haas_runner(root/'cache'),cls)
                finally:
                    export=asr._HAAS_RUNNER_EXPORTS.pop(os.getpid(),None)
                    if export:
                        work,source,_=export; sys.path.remove(str(source)); work.cleanup()
                    for name in tuple(sys.modules):
                        if name=='ondevice' or name.startswith('ondevice.'): sys.modules.pop(name)

if __name__=='__main__': unittest.main(verbosity=2)
