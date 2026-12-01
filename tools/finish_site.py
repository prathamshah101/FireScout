from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'docs/js/demo.js';t=p.read_text(encoding='utf8')
t=t.replace("function map(parent,array,title,kind)","function map(parent,array,title,kind,selected=null)")
t=t.replace("canvas.onclick=()=>", "if(selected){ctx.strokeStyle='#5EEAD4';ctx.lineWidth=.3;for(let by=0;by<8;by++)for(let bx=0;bx<8;bx++){if(selected.slice(by*8,by*8+8).some(row=>row.slice(bx*8,bx*8+8).some(Boolean)))ctx.strokeRect(bx*8+.2,by*8+.2,7.6,7.6)}}canvas.onclick=()=>")
t=t.replace("view==='errors'?'errors':'prob');", "view==='errors'?'errors':'prob',view==='priority'?r.selected:null);")
t=t.replace("if(kind==='prob'){", "if(kind==='prob'){if(v===null)return '#8D9AAF';")
t=t.replace("(r.priority[Math.floor(y/8)*8+Math.floor(x/8)]??lo-lo-1)","r.priority[Math.floor(y/8)*8+Math.floor(x/8)]")
t=t.replace("row.map(v=>(v-lo)/scale)","row.map(v=>v===null?null:(v-lo)/scale)")
t=t.replace('Priority is scaled per method from its minimum to maximum.', 'Teal outlines mark acquired regions; gray marks ineligible. Priority is scaled per method from its minimum to maximum.')
p.write_text(t,encoding='utf8')
p=ROOT/'docs/resources.html';t=p.read_text(encoding='utf8');t=t.replace('<h2>Research materials</h2>','<h2>Research materials</h2><p><a href="https://github.com/prathamshah101/FireScout/blob/main/PRESENTATION_GUIDE.md">Slide-by-slide speaking guide</a></p>');p.write_text(t,encoding='utf8')
p=ROOT/'README.md';t=p.read_text(encoding='utf8');t=t.replace('# FireScout\n','# FireScout\n\n**[Public research website](https://prathamshah101.github.io/FireScout/)** · [17-slide presentation](https://prathamshah101.github.io/FireScout/presentation.html) · [Interactive saved-results Demo Lab](https://prathamshah101.github.io/FireScout/demo.html)\n\nThe static site runs without Python and presents saved results, not live inference. [Speaking guide](PRESENTATION_GUIDE.md).\n',1);p.write_text(t,encoding='utf8')
