const NUMBER = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
const INTEGER = /^[+-]?\d+$/;
const NULLS = new Set(['none', 'null']);
const BOOLEAN = new Set(['true', 'false']);
const INTEGER_PARAMS = /(?:^|_)(?:n_estimators|max_depth|min_samples_split|min_samples_leaf|max_leaf_nodes|n_neighbors|degree|max_iter|num_leaves|min_child_samples|iterations|depth|random_state|n_jobs)$/;
const POSITIVE_PARAMS = /(?:alpha|^c$|learning_rate|n_estimators|n_neighbors|min_samples_split|min_samples_leaf|max_iter|degree|num_leaves|iterations|depth)$/i;
const UNIT_PARAMS = /^(?:subsample|colsample_bytree|colsample_bylevel|colsample_bynode|l1_ratio|validation_fraction)$/i;
export function validateHpoValue(raw, parameter, options = []) {
  const s = String(raw ?? '').trim();
  if (!s) return { error: 'Enter a value.' };
  const examples = Array.isArray(options) ? options : [];
  const hasNumber = examples.some((v) => typeof v === 'number');
  const hasBool = examples.some((v) => typeof v === 'boolean');
  const hasNull = examples.some((v) => v === null);
  const hasString = examples.some((v) => typeof v === 'string');
  if (NULLS.has(s.toLowerCase())) return hasNull ? { value: null } : { error: 'This parameter does not allow None.' };
  if (BOOLEAN.has(s.toLowerCase())) return hasBool ? { value: s.toLowerCase() === 'true' } : { error: 'This parameter requires a different value type.' };
  if (hasBool && !hasNumber && !hasString) return { error: 'Choose true or false.' };
  if (hasString && !hasNumber) return examples.includes(s) ? { value: s } : { error: `Choose one of: ${examples.join(', ')}.` };
  if (!NUMBER.test(s)) return { error: 'Enter a valid number.' };
  const value = Number(s);
  if (!Number.isFinite(value)) return { error: 'Enter a finite number.' };
  const integer = (hasNumber && examples.filter((v) => typeof v === 'number').every(Number.isInteger)) || INTEGER_PARAMS.test(parameter);
  if (integer && (!INTEGER.test(s) || !Number.isSafeInteger(value))) return { error: 'Enter a whole number.' };
  if (POSITIVE_PARAMS.test(parameter) && value <= 0) return { error: 'Enter a number greater than zero.' };
  if (UNIT_PARAMS.test(parameter) && (value < 0 || value > 1 || (parameter.startsWith('colsample') || parameter === 'subsample') && value === 0)) return { error: 'Enter a value between 0 and 1 (exclusive of 0 where required).' };
  if (parameter === 'min_samples_split' && value < 2 && integer) return { error: 'Enter an integer of at least 2.' };
  return { value };
}
export function validateHpoSetting(setting, parameter, options = []) {
  if (!setting || setting.mode === 'auto') return { values: [] };
  if (setting.mode === 'range') return setting.picked?.length ? { values: setting.picked } : { error: 'Select at least one value.' };
  if (setting.mode === 'fixed') {
    const result = validateHpoValue(setting.fixed, parameter, options);
    return result.error ? result : { values: [result.value] };
  }
  if (setting.mode === 'custom') {
    const tokens = String(setting.custom ?? '').split(',');
    if (tokens.some((t) => !t.trim())) return { error: 'Enter comma-separated values without empty entries.' };
    const values = [];
    for (const token of tokens) {
      const result = validateHpoValue(token, parameter, options);
      if (result.error) return { error: `Value “${token.trim()}”: ${result.error}` };
      values.push(result.value);
    }
    return { values };
  }
  return { error: 'Invalid tuning mode.' };
}
export function validatePredictionValue(field, raw) {
  const s = String(raw ?? '').trim();
  if (!s) return field.missing_allowed ? '' : 'This field is required.';
  if (field.kind === 'number') {
    if (!NUMBER.test(s) || !Number.isFinite(Number(s))) return 'Enter a valid number.';
  }
  if (field.kind === 'choice' && !(field.options || []).some((o) => String(o) === s)) return 'Choose an available option.';
  return '';
}
