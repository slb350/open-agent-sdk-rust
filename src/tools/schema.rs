/// Normalizes the schema forms documented by [`Tool::new`].
fn convert_schema_to_openai(schema: Value) -> Value {
    let mut properties = match schema {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    if schema_form::is_full_object_schema(&properties) {
        properties
            .entry("properties")
            .or_insert_with(|| serde_json::json!({}));
        return Value::Object(properties);
    }

    // The caller gave us the map. Keep nested schemas in place and copy only the
    // names that also have to appear in the required list.
    let mut required = Vec::new();
    properties.retain(|name, property| {
        let is_required = match property {
            Value::String(alias) => {
                *property = type_to_json_schema(alias);
                true
            }
            Value::Object(fields) => {
                let optional = fields.remove("optional").and_then(|v| v.as_bool()) == Some(true);
                fields
                    .remove("required")
                    .and_then(|v| v.as_bool())
                    .unwrap_or_else(|| !optional && !fields.contains_key("default"))
            }
            _ => return false,
        };
        if is_required {
            required.push(Value::String(name.clone()));
        }
        true
    });

    let mut normalized = serde_json::json!({"type": "object"});
    normalized["properties"] = Value::Object(properties);
    normalized["required"] = Value::Array(required);
    normalized
}

/// Maps shorthand type names to JSON Schema types; unknown names become strings.
fn type_to_json_schema(type_str: &str) -> Value {
    let json_type = match type_str {
        "string" | "str" => "string",

        "integer" | "int" | "i32" | "i64" | "u32" | "u64" => "integer",

        "number" | "float" | "f32" | "f64" => "number",

        "boolean" | "bool" => "boolean",

        "array" | "list" | "vec" => "array",

        "object" | "dict" | "map" => "object",

        _ => "string",
    };

    serde_json::json!({ "type": json_type })
}
