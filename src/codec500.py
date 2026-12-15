"""Portable 40 ms stateful ONNX inference for the exported 82k codec.

Native 8 kHz mono input only. Model assets are supplied separately.
No training, normalization estimation, resampling, or output-head trimming.
"""
from pathlib import Path
import argparse,struct
import numpy as np

def pack_indices(values):
    accumulator=bits=0; output=bytearray()
    for value in values:
        value=int(value)
        if not 0<=value<1024:raise ValueError('RVQ indices must be 10-bit values')
        accumulator=(accumulator<<10)|value;bits+=10
        while bits>=8:
            bits-=8;output.append((accumulator>>bits)&255)
        accumulator &= (1<<bits)-1
    if bits:output.append(accumulator<<(8-bits))
    return bytes(output)

def unpack_indices(payload,count):
    if len(payload)!=(count*10+7)//8:raise ValueError('Unexpected packed payload size')
    accumulator=bits=0;values=[]
    for byte in payload:
        accumulator=(accumulator<<8)|byte;bits+=8
        while bits>=10 and len(values)<count:
            bits-=10;values.append((accumulator>>bits)&1023)
        accumulator &= (1<<bits)-1
    if len(values)!=count or accumulator:raise ValueError('Invalid payload or nonzero padding')
    return values

def make_container(samples,codes):
    frames=(samples+319)//320
    if samples<=0 or len(codes)!=2*frames:raise ValueError('Inconsistent samples and frame count')
    return struct.pack('<4sII',b'FC36',samples,frames)+pack_indices(codes)

def read_container(blob):
    if len(blob)<12:raise ValueError('Missing FC36 header')
    magic,samples,frames=struct.unpack('<4sII',blob[:12])
    if magic!=b'FC36' or samples<=0 or frames!=(samples+319)//320:raise ValueError('Invalid FC36 header')
    return samples,unpack_indices(blob[12:],2*frames)

class Graph:
    def __init__(self,path):
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        self.inputs=self.session.get_inputs();self.reset()
    @staticmethod
    def dtype(meta):return np.float16 if meta.type=='tensor(float16)' else np.float32
    def reset(self):
        self.states=[np.zeros(x.shape,dtype=self.dtype(x)) for x in self.inputs[1:]]
    def step(self,frame):
        x=np.asarray(frame,dtype=self.dtype(self.inputs[0])).reshape(self.inputs[0].shape)
        outputs=self.session.run(None,dict(zip([m.name for m in self.inputs],[x,*self.states])))
        self.states=outputs[1:]
        return np.asarray(outputs[0],dtype=np.float32).reshape(-1)

class Codec500:
    def __init__(self,model_dir):
        p=Path(model_dir)
        self.encoder=Graph(p/'onnx_flat/funcodec_weightnorm500_encoder_step40ms_fp16.onnx')
        self.decoder=Graph(p/'onnx_flat/funcodec_weightnorm500_decoder_step40ms_fp16.onnx')
        self.books=np.fromfile(p/'assets/codebooks_q2_f32le.bin',dtype='<f4').reshape(2,1024,128)
        self.norms=np.square(self.books.astype(np.float64)).sum(axis=2)
    def encode(self,audio):
        audio=np.asarray(audio,dtype=np.float32)
        if audio.ndim!=1 or not len(audio) or not np.isfinite(audio).all():raise ValueError('Expected finite mono audio')
        self.encoder.reset();codes=[]
        for frame in np.pad(audio,(0,(-len(audio))%320)).reshape(-1,320):
            residual=self.encoder.step(frame).astype(np.float64)
            for k in range(2):
                distances=np.dot(residual,residual)-2*self.books[k].astype(np.float64).dot(residual)+self.norms[k]
                code=int(distances.argmin());codes.append(code);residual-=self.books[k,code]
        return make_container(len(audio),codes)
    def decode(self,blob):
        samples,codes=read_container(blob);self.decoder.reset();frames=[]
        for c1,c2 in np.asarray(codes).reshape(-1,2):
            z=self.books[0,c1]+self.books[1,c2];frames.append(self.decoder.step(z))
        return np.concatenate(frames)[:samples]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from scipy.io import wavfile
    rate,audio=wavfile.read(args.input)
    if rate!=8000 or audio.ndim!=1:raise ValueError('Input must be mono 8000 Hz; resample explicitly upstream')
    if audio.dtype==np.int16:audio=audio.astype(np.float32)/32768
    elif np.issubdtype(audio.dtype,np.floating):audio=audio.astype(np.float32)
    else:raise ValueError('Use PCM16 or floating-point WAV')
    codec=Codec500(args.models);blob=codec.encode(audio);reconstructed=codec.decode(blob)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    wavfile.write(args.output,8000,reconstructed.astype(np.float32))
    args.output.with_suffix('.fc36').write_bytes(blob)
    print(f'{len(audio)} samples; {(len(audio)+319)//320} frames; 500 useful bps; {len(blob)} file bytes including header/padding')

if __name__=='__main__':main()
