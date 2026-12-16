import test from 'node:test';
import assert from 'node:assert/strict';
import { webcrypto } from 'node:crypto';

async function load({blocked=false}={}) {
  const values=new Map(), calls=[];
  global.window={
    location:{origin:'http://localhost:5173'}, crypto:webcrypto,
    localStorage:{
      getItem(k){if(blocked)throw Error('blocked');return values.get(k)??null;},
      setItem(k,v){if(blocked)throw Error('blocked');values.set(k,v);},
      removeItem(k){if(blocked)throw Error('blocked');values.delete(k);},
    },
    dispatchEvent(){},
    fetch:async (...args)=>{calls.push(args);return {ok:true};},
  };
  const session=await import('../src/services/session.js?case='+Math.random());
  return {session,values,calls};
}

test('guest id stays stable and is attached to requests',async()=>{
  const {session:s}=await load();
  assert.match(s.getGuestId(),/^[a-f0-9]{24}$/);
  assert.equal(s.identityHeaders()['X-Guest-Id'],s.getGuestId());
});
test('signup session, reload and logout use the correct identity',async()=>{
  const {session:s,values}=await load();
  s.setSession('token',{name:'Sin'});
  assert.equal(s.getToken(),'token');assert.equal(s.getUser().name,'Sin');
  const reload=await import('../src/services/session.js?reload='+Math.random());
  assert.equal(reload.getToken(),'token');
  assert.deepEqual(s.identityHeaders(),{Authorization:'Bearer token'});
  assert.match(s.withIdentity('/api/download?format=csv'),/&access_token=token$/);
  s.clearSession();assert.equal(s.getUser(),null);assert.equal(s.getToken(),null);
  assert.ok(s.identityHeaders()['X-Guest-Id']);assert.equal(values.has('automl.token'),false);
});
test('blocked local storage keeps a working session in memory until logout',async()=>{
  const {session:s}=await load({blocked:true});
  const guest=s.getGuestId();assert.equal(s.getGuestId(),guest);
  s.setSession('token',{name:'Sin'});
  assert.equal(s.getToken(),'token');assert.equal(s.getUser().name,'Sin');
  s.clearSession();assert.equal(s.getToken(),null);
});
test('identity wrapper attaches credentials only to same-origin API calls',async()=>{
  const {session:s,calls}=await load();s.setSession('private-token',{name:'Sin'});s.installIdentity();
  await window.fetch('/api/runs');
  assert.equal(calls[0][1].headers.get('Authorization'),'Bearer private-token');
  await window.fetch('https://external.example/api/collect');
  assert.equal(new Headers(calls[1][1].headers).get('Authorization'),null);
  await window.fetch('/other');
  assert.equal(new Headers(calls[2][1].headers).get('Authorization'),null);
});
test('wrapper preserves explicitly supplied headers and installs once',async()=>{
  const {session:s,calls}=await load();s.installIdentity();const first=window.fetch;s.installIdentity();
  assert.equal(window.fetch,first);
  await window.fetch('/api/runs',{headers:{Authorization:'Bearer explicit'}});
  assert.equal(calls[0][1].headers.get('Authorization'),'Bearer explicit');
});
