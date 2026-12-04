#!/bin/bash
# Regenerates src/options_schema.rs (every BuiltinOptions / BuiltinOptions2
# table: field slots, kinds, defaults) and src/operators.rs (BuiltinOperator
# codes) from TensorFlow Lite's schema as flatc's Python bindings carry it
# (ai_edge_litert/schema_py_generated.py in the ai-edge-litert wheel;
# Apache-2.0). Only reads that file as text: no Python runs. Needed only
# when the schema grows.
#
# usage: tools/tflite-io/gen_schema.sh <path to schema_py_generated.py>
set -euo pipefail
SRC="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# 1. The tables, their fields and the unions, as lines:
#   UNION <1|2> <code> <table> / TABLE <name> <numfields> /
#   FIELD <Table>Add<Field>(builder, <slot> <kind> <default> /
#   VEC <Table>Start<Field>Vector <elem size> / STR <table> <attr>
awk '
/^class BuiltinOptions\(object\)/ {u=1; next}
/^class BuiltinOptions2\(object\)/ {u=2; next}
u && /^    [A-Za-z0-9_]+ = [0-9]+$/ { if ($1!="NONE") print "UNION", u, $3, $1; next }
u && !/^    / {u=0}
/^class [A-Za-z0-9_]+T\(object\)/ { cls=$2; sub(/T\(object\):?/, "", cls) }
/= builder.CreateString\(self\./ { a=$0; sub(/.*CreateString\(self\./, "", a); sub(/\).*/, "", a); print "STR", cls, a }
/^def [A-Za-z0-9_]+Start\(builder\)/ { t=$2; sub(/Start\(builder\).*/, "", t); getline; n=$0; sub(/.*StartObject\(/, "", n); sub(/\).*/, "", n); print "TABLE", t, n }
/^def [A-Za-z0-9_]+Add[A-Za-z0-9_]+\(builder, / {
  h=$2; getline; l=$0
  if (l !~ /Slot\(/) next
  k=l; sub(/.*builder\.Prepend/, "", k); sub(/Slot\(.*/, "", k)
  s=l; sub(/.*Slot\(/, "", s); sub(/,.*/, "", s)
  d=l; sub(/.*, /, "", d); sub(/\)$/, "", d)
  print "FIELD", h, s, k, d
}
/^def [A-Za-z0-9_]+Start[A-Za-z0-9_]+Vector\(builder, numElems\)/ {
  h=$2; sub(/\(builder.*/, "", h); l=$0
  if (l !~ /StartVector/) { getline; l=$0 }
  e=l; sub(/.*StartVector\(/, "", e); sub(/,.*/, "", e)
  print "VEC", h, e
}' "$SRC" > "$TMP/schema.txt"

# 2. Per union member: T <union> <code> <name> <numfields>, then
#   F <slot> <kind> <default> <Field> (kind Vec<n> / Str for offsets).
awk '
$1=="UNION"{u[$4]=$2" "$3; order[++n]=$4}
$1=="TABLE"{nf[$2]=$3}
$1=="FIELD"{f=$2; sub(/\(builder,$/,"",f); fl[++m]=f" "$3" "$4" "$5}
$1=="VEC"{v[$2]=$3}
$1=="STR"{s[$2" "$3]=1}
END{
 for(i=1;i<=n;i++){t=order[i]; printf "T %s %s %s\n", u[t], t, nf[t];
  for(j=1;j<=m;j++){split(fl[j],a," "); p=t"Add"; if(index(a[1],p)==1){fn=substr(a[1],length(p)+1); k=a[3];
    if(k=="UOffsetTRelative"){ if((t"Start"fn"Vector") in v) k="Vec"v[t"Start"fn"Vector"]; else { at=tolower(substr(fn,1,1)) substr(fn,2); if((t" "at) in s) k="Str"; else k="TABLE?"} }
    printf "  F %s %s %s %s\n", a[2], k, a[4], fn}}}
}' "$TMP/schema.txt" > "$TMP/opts.txt"
if grep -q "TABLE?" "$TMP/opts.txt"; then
    echo "an options table has a sub-table field: options.rs does not support those" >&2
    exit 1
fi

# 3. The Rust tables.
awk '
function snake(s,   r,i,c,p,n){ r=""; for(i=1;i<=length(s);i++){c=substr(s,i,1); p=substr(s,i-1,1); n=substr(s,i+1,1); if(i>1 && c ~ /[A-Z]/ && (p ~ /[a-z0-9]/ || (p ~ /[A-Z]/ && n ~ /[a-z]/))) r=r "_"; r=r tolower(c)} return r }
BEGIN{ km["Bool"]="Bool"; km["Int8"]="I8"; km["Uint8"]="U8"; km["Int16"]="I16"; km["Uint16"]="U16"; km["Int32"]="I32"; km["Uint32"]="U32"; km["Int64"]="I64"; km["Uint64"]="U64"; km["Float32"]="F32"; km["Float64"]="F64"; km["Str"]="Str"; km["Vec1"]="Vec(1)"; km["Vec2"]="Vec(2)"; km["Vec4"]="Vec(4)"; km["Vec8"]="Vec(8)"
 print "// Generated from TensorFlow Lite'"'"'s schema.fbs (Apache-2.0), by way of the"; print "// flatc Python bindings in ai-edge-litert 2.3.0: every BuiltinOptions and"; print "// BuiltinOptions2 table with its field slots, kinds and defaults."; print ""; print "use crate::options::{FieldDef, Kind::*, TableDef};"; print ""; }
$1=="T"{ if(open) print "    ]),"; else { print "const fn t(union: u8, code: u8, name: &'"'"'static str, num_fields: u16, fields: &'"'"'static [FieldDef]) -> TableDef {\n    TableDef { union, code, name, num_fields, fields }\n}\n\nconst fn f(slot: u16, kind: crate::options::Kind, default: f64, name: &'"'"'static str) -> FieldDef {\n    FieldDef { slot, kind, default, name }\n}\n\n#[rustfmt::skip]\npub static OPTIONS: &[TableDef] = &[" }; open=1; printf "    t(%s, %s, \"%s\", %s, &[\n", $2, $3, $4, $5 }
$1=="F"{ d=$4; if(d !~ /\./) d=d ".0"; printf "        f(%s, %s, %s, \"%s\"),\n", $2, km[$3], d, snake($5) }
END{ print "    ]),\n];" }' "$TMP/opts.txt" > "$HERE/src/options_schema.rs"

{
    echo "// BuiltinOperator codes and names from TensorFlow Lite's schema.fbs"
    echo "// (Apache-2.0)."
    echo ""
    echo "#[rustfmt::skip]"
    echo "pub static OPERATORS: &[(i32, &str)] = &["
    awk '/^class BuiltinOperator\(object\)/{p=1;next} p&&/^    [A-Z0-9_]+ = -?[0-9]+$/{printf "    (%s, \"%s\"),\n", $3, $1; next} p&&!/^    /{exit}' "$SRC"
    echo "];"
} > "$HERE/src/operators.rs"
rustfmt --edition 2024 "$HERE/src/options_schema.rs" "$HERE/src/operators.rs"
echo "wrote $HERE/src/options_schema.rs, $HERE/src/operators.rs"
