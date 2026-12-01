document.querySelector('header>a').classList.add('brand');
const dialog=document.getElementById('zoom');document.getElementById('closeZoom').onclick=()=>dialog.close();document.querySelectorAll('a.enlarge').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();dialog.querySelector('img').src=a.href;dialog.querySelector('img').alt=a.querySelector('img').alt;dialog.showModal()}));
async function loadJSON(path){const r=await fetch(path);if(!r.ok)throw Error(`Cannot load ${path}: ${r.status}`);return r.json()}
function simpleTable(rows,columns){return '<thead><tr>'+columns.map(c=>'<th>'+c[1]+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+columns.map(c=>'<td>'+r[c[0]]+'</td>').join('')+'</tr>').join('')+'</tbody>'}
