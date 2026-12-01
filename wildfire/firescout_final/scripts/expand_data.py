"""CRC-verified selective ZIP range extraction; existing pilot data is never modified."""
from pathlib import Path
import sys,urllib.request,zipfile,zlib,struct,json,time,threading,concurrent.futures as cf,os,re,shutil
ROOT=Path(__file__).resolve().parents[1];EXPLORATION=ROOT.parents[1];PILOT=ROOT.parent/'active_sensing'
sys.path.insert(0,str(EXPLORATION));from peek_zip import Remote
URL='https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread/resolve/main/data/train.zarr.zip'
VARIABLES=['elevation','th','vs','tmmn','tmmx','sph','pr','pdsi','NDVI','population','erc','PrevFireMask','FireMask']

def main():
    out=ROOT/'data/train_expanded.zarr';out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();end_time=time.time()+1200
    source=ROOT.parent/'samples/train_subset.zarr'
    # Link/copy existing content once; no existing first-chunk data is downloaded again.
    for path in source.rglob('*'):
        if not path.is_file() or path.name=='SUBSET_NOTICE.txt':continue
        relative=path.relative_to(source);dest=out/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            try:os.link(path,dest)
            except OSError:shutil.copy2(path,dest)
    remote=Remote(URL);archive=zipfile.ZipFile(remote)
    entries=[i for i in archive.infolist() if len(i.filename.split('/'))==3 and i.filename.split('/')[1] in VARIABLES and re.fullmatch(r'[1-4]\.[0-3]\.[0-3]',i.filename.split('/')[-1])]
    metadata=[dict(name=i.filename,header_offset=i.header_offset,compressed_size=i.compress_size,size=i.file_size,compression=i.compress_type,crc32=i.CRC) for i in entries]
    (ROOT/'data/remote_zip_manifest.json').write_text(json.dumps(dict(url=URL,archive_bytes=remote.size,selected_chunks=[1,2,3,4],entries=metadata),indent=2))
    lock=threading.Lock();totals=[0,0];shared_url=remote.url
    def fetch(info):
        nonlocal shared_url
        dest=out/Path(info.filename).relative_to('train.zarr');assert dest.resolve().is_relative_to(out.resolve())
        if dest.exists() and dest.stat().st_size==info.file_size and zlib.crc32(dest.read_bytes())==info.CRC:return 'cached'
        for attempt in range(3):
            if time.time()>end_time:raise TimeoutError('Twenty-minute download budget reached; completed chunks retained.')
            lo=info.header_offset;hi=min(remote.size-1,lo+info.compress_size+4096)
            address=shared_url if attempt==0 else URL+'?download=true&firescout_offset='+str(lo)
            request=urllib.request.Request(address,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'FireScout-academic-project'})
            try:
                with urllib.request.urlopen(request,timeout=60) as response:
                    actual=response.headers.get('Content-Range','')
                    if not actual.startswith(f'bytes {lo}-'):raise RuntimeError('Server did not honor exact range; refuse full-file download.')
                    block=response.read(hi-lo+1)
                header=struct.unpack_from('<IHHHHHIIIHH',block);assert header[0]==0x04034b50
                offset=30+header[-2]+header[-1];compressed=block[offset:offset+info.compress_size]
                if len(compressed)!=info.compress_size:raise RuntimeError('Local ZIP header exceeds range allowance')
                data=zlib.decompress(compressed,-15) if info.compress_type==8 else compressed if info.compress_type==0 else None
                if data is None or len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:raise RuntimeError('ZIP member CRC/length mismatch')
                dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix(dest.suffix+'.download');temp.write_bytes(data);temp.replace(dest)
                with lock:
                    totals[0]+=1;totals[1]+=len(block)
                    if totals[0]%40==0:print('New chunks',totals[0],'downloaded MB',round(totals[1]/1e6,1),'elapsed',round(time.perf_counter()-start,1),flush=True)
                return 'downloaded'
            except Exception:
                if attempt==2:raise
    with cf.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(fetch,entries))
    result=dict(url=URL,entries=len(entries),new_files=results.count('downloaded'),reused_files=results.count('cached'),bytes_transferred=totals[1],seconds=time.perf_counter()-start,
        mean_megabytes_per_second=totals[1]/1e6/max(time.perf_counter()-start,1),intended_available_positions=9365,first_chunk_reused=True,crc_verified=True)
    (ROOT/'data/download_complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
