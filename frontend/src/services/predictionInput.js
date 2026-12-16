// Keep the schema's columns present even when an optional value is blank.
// The backend applies its saved missing-value transform to explicit nulls.
export function buildManualPredictionRow(fields, values) {
  return Object.fromEntries(fields.map((field) => {
    const value = values[field.name];
    if (value === "" || value === undefined || value === null) return [field.name, null];
    return [field.name, field.kind === "number" || field.numeric_choice ? Number(value) : value];
  }));
}
