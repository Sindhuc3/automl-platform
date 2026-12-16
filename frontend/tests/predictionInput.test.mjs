import test from 'node:test';
import assert from 'node:assert/strict';
import { buildManualPredictionRow } from '../src/services/predictionInput.js';

test('blank optional values remain explicit nulls rather than missing columns',()=>{
  const row=buildManualPredictionRow([
    {name:'Age',kind:'number',missing_allowed:true},
    {name:'Pclass',kind:'choice',numeric_choice:true},
    {name:'Sex',kind:'choice'},
  ],{Age:'',Pclass:'3',Sex:'female'});
  assert.deepEqual(row,{Age:null,Pclass:3,Sex:'female'});
});
test('zero stays zero and missing values are not coerced into zero',()=>{
  assert.deepEqual(buildManualPredictionRow([{name:'a',kind:'number'},{name:'b',kind:'number'},{name:'c',kind:'number'}],{a:'0',b:null}),{a:0,b:null,c:null});
});
