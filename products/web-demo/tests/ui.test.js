/* Portable, dependency-free smoke tests of the UI logic. The small test DOM
   validates bindings and events; it is not a browser rendering engine. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const M = require('../src/model.js');
const html = fs.readFileSync(path.join(__dirname,'../index.html'),'utf8');
const app = fs.readFileSync(path.join(__dirname,'../src/app.js'),'utf8');

class Element {
  constructor(tag='div') { this.tag=tag; this.children=[]; this.value=''; this.textContent=''; this.style={}; this.attrs={}; this.listeners={}; this.hidden=false; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children=[...nodes]; }
  setAttribute(name,value) { this.attrs[name]=String(value); }
  addEventListener(name,fn) { this.listeners[name]=fn; }
  fire(name) { assert.ok(this.listeners[name],`missing ${name} handler`);this.listeners[name](); }
}
function boot() {
  const elements=new Map();
  // Read IDs and initial input values from the actual delivered HTML.
  for(const match of html.matchAll(/<([\w-]+)\b([^>]*?)\bid="([^"]+)"([^>]*)>/g)) {
    const [,tag,pre,id,post]=match;
    assert.ok(!elements.has(id),`duplicate id ${id}`);
    const el=new Element(tag),attrs=pre+post;
    const value=attrs.match(/\bvalue="([^"]*)"/);
    if(value)el.value=value[1];
    if(tag==='textarea')el.value=html.slice(match.index+match[0].length).split('</textarea>')[0];
    elements.set(id,el);
  }
  const document={getElementById(id){assert.ok(elements.has(id),`missing id ${id}`);return elements.get(id);},createElement(tag){return new Element(tag);},createElementNS(_,tag){return new Element(tag);}};
  vm.runInNewContext(app,{window:{HypernetworkModel:M},document,Intl,Math,Number,console});
  return id=>document.getElementById(id);
}
test('UI initializes and computes all panels using HTML defaults',()=>{
  const $=boot();
  assert.equal($('rate-ratio').textContent,'1,501×');
  assert.equal($('duration-ratio').textContent,'66,6%');
  assert.equal($('order-rows').children.length,3);
  assert.equal($('H-result').textContent,'0,750');
  assert.equal($('H-multiplier').textContent,'1,750×');
  assert.equal($('clock-result').textContent,'0,399800');
  assert.equal($('clock-rows').children.length,2);
  assert.equal($('nodes').children.length,14);
  assert.ok($('jsd-result').textContent!=='—');
});
test('UI handles slider changes and redraws cross-links',()=>{
  const $=boot();
  $('connectivity').value='0';$('connectivity').fire('input');
  assert.equal($('rate-ratio').textContent,'1,000×');
  assert.ok($('cross-edges').children.every(e=>e.attrs.opacity==='0'));
  $('connectivity').value='100';$('connectivity').fire('input');
  assert.equal($('rate-ratio').textContent,'2,001×');
  assert.ok($('cross-edges').children.every(e=>Number(e.attrs.opacity)>0));
});
test('UI validates invalid values and recovers after editing',()=>{
  const $=boot();
  $('positions').value='0;0';$('positions').fire('input');
  assert.equal($('H-result').textContent,'—');
  assert.equal($('H-error').hidden,false);
  $('positions').value='1;1';$('positions').fire('input');
  assert.equal($('H-result').textContent,'0,500');
  assert.equal($('H-error').hidden,true);
  $('spectrum-b').value='10;20';$('spectrum-b').fire('input');
  assert.equal($('spectra-error').hidden,false);
  $('series').value='0;100;10\n0;200;20';$('series').fire('input');
  assert.equal($('clock-error').hidden,false);
});
