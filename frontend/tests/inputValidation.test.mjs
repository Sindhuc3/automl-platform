import test from 'node:test';
import assert from 'node:assert/strict';
import { validateHpoValue, validateHpoSetting, validatePredictionValue } from '../src/services/inputValidation.js';
test('numeric HPO parameters reject text and wrong integer types', () => {
 assert.ok(validateHpoValue('hello','alpha',[0.1,1]).error);
 assert.ok(validateHpoValue('5.5','n_estimators',[10,100]).error);
 assert.equal(validateHpoValue('0.1','alpha',[0.01,1]).value,0.1);
 assert.ok(validateHpoValue('-1','alpha',[0.01,1]).error);
});
test('HPO lists and nullable choices are validated', () => {
 assert.ok(validateHpoSetting({mode:'custom',custom:'0.1, abc'},'alpha',[0.1,1]).error);
 assert.deepEqual(validateHpoSetting({mode:'custom',custom:'0.1, 1'},'alpha',[0.1,1]).values,[0.1,1]);
 assert.ok(validateHpoSetting({mode:'range',picked:[]},'alpha',[0.1]).error);
 assert.equal(validateHpoValue('None','max_depth',[null,3]).value,null);
});
test('new prediction values validate before request', () => {
 assert.ok(validatePredictionValue({kind:'number',missing_allowed:false},'oops'));
 assert.ok(validatePredictionValue({kind:'number',missing_allowed:false},''));
 assert.equal(validatePredictionValue({kind:'number',missing_allowed:false},'10.5'),'');
 assert.equal(validatePredictionValue({kind:'number',missing_allowed:true},''),'');
});
