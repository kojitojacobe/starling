//! Starling: GLSL's `mediump` as SPIR-V's `RelaxedPrecision`, which lets a phone's GPU work in
//! 16 bits. The variables carry it ([`crate::LocalVariable::relaxed`],
//! [`crate::MemoryDecorations::RELAXED`]); an operation has it when all its operands do, and a
//! constant goes with either (GLSL ES 3.20, 4.7.3). What a uniform, a texture or a function
//! gives stays whole, and becomes relaxed once a relaxed variable holds it.

use crate::{arena::HandleSet, Expression as Ex, Handle, Module, TypeInner};

/// Whether the decoration applies to a `ty`: 32-bit numbers, and arrays of them.
fn numbers(module: &Module, ty: Handle<crate::Type>) -> bool {
    match module.types[ty].inner {
        TypeInner::Array { base, .. } => numbers(module, base),
        ref inner => {
            !matches!(inner, TypeInner::Atomic(_) | TypeInner::ValuePointer { .. })
                && inner
                    .scalar()
                    .is_some_and(|s| s.width == 4 && s.kind != crate::ScalarKind::Bool)
        }
    }
}

pub(super) fn local(module: &Module, variable: &crate::LocalVariable) -> bool {
    variable.relaxed && numbers(module, variable.ty)
}

pub(super) fn global(module: &Module, variable: &crate::GlobalVariable) -> bool {
    variable.space == crate::AddressSpace::Private
        && (variable.memory_decorations).contains(crate::MemoryDecorations::RELAXED)
        && numbers(module, variable.ty)
}

/// The expressions of `function` whose value is relaxed.
pub(super) fn expressions(
    module: &Module,
    function: &crate::Function,
) -> HandleSet<crate::Expression> {
    let mut values = HandleSet::for_arena(&function.expressions);
    if !function.local_variables.iter().any(|(_, v)| v.relaxed)
        && !(module.global_variables.iter()).any(|(_, v)| global(module, v))
    {
        return values;
    }
    // Pointers into relaxed variables, and values without a precision of their own.
    let mut pointers = HandleSet::for_arena(&function.expressions);
    let mut constants = HandleSet::for_arena(&function.expressions);
    for (handle, expression) in function.expressions.iter() {
        // Some operands relaxed and the others constants.
        let mut any = false;
        let mut all = true;
        let mut operand = |e: Handle<Ex>| {
            any |= values.contains(e);
            all &= values.contains(e) || constants.contains(e);
        };
        match *expression {
            Ex::Literal(_) | Ex::Constant(_) | Ex::Override(_) | Ex::ZeroValue(_) => {
                constants.insert(handle);
                continue;
            }
            Ex::LocalVariable(v) => {
                if local(module, &function.local_variables[v]) {
                    pointers.insert(handle);
                }
                continue;
            }
            Ex::GlobalVariable(v) => {
                if global(module, &module.global_variables[v]) {
                    pointers.insert(handle);
                }
                continue;
            }
            Ex::Access { base, .. } | Ex::AccessIndex { base, .. } => {
                if pointers.contains(base) {
                    pointers.insert(handle);
                    continue;
                }
                operand(base);
            }
            Ex::Load { pointer } => {
                if pointers.contains(pointer) {
                    values.insert(handle);
                }
                continue;
            }
            Ex::Compose { ref components, .. } => components.iter().for_each(|&c| operand(c)),
            Ex::Splat { value: e, .. }
            | Ex::Swizzle { vector: e, .. }
            | Ex::Derivative { expr: e, .. } => operand(e),
            Ex::Unary { op, expr } if op != crate::UnaryOperator::LogicalNot => operand(expr),
            Ex::As {
                expr,
                kind: crate::ScalarKind::Float,
                convert: None | Some(4),
            } => operand(expr),
            Ex::Binary { op, left, right } => {
                use crate::BinaryOperator as Bo;
                // Comparisons give booleans; bits are not numbers a half holds.
                if matches!(op, Bo::Add | Bo::Subtract | Bo::Multiply | Bo::Divide | Bo::Modulo) {
                    operand(left);
                    operand(right);
                }
            }
            Ex::Select { accept, reject, .. } => {
                operand(accept);
                operand(reject);
            }
            Ex::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                use crate::MathFunction as Mf;
                // Those that take a number's bits apart, or give more than one value.
                if !matches!(
                    fun,
                    Mf::Modf
                        | Mf::Frexp
                        | Mf::QuantizeToF16
                        | Mf::CountTrailingZeros
                        | Mf::CountLeadingZeros
                        | Mf::CountOneBits
                        | Mf::ReverseBits
                        | Mf::ExtractBits
                        | Mf::InsertBits
                        | Mf::FirstTrailingBit
                        | Mf::FirstLeadingBit
                        | Mf::Pack4x8snorm
                        | Mf::Pack4x8unorm
                        | Mf::Pack2x16snorm
                        | Mf::Pack2x16unorm
                        | Mf::Pack2x16float
                        | Mf::Unpack4x8snorm
                        | Mf::Unpack4x8unorm
                        | Mf::Unpack2x16snorm
                        | Mf::Unpack2x16unorm
                        | Mf::Unpack2x16float
                ) {
                    [Some(arg), arg1, arg2, arg3]
                        .into_iter()
                        .flatten()
                        .for_each(operand);
                }
            }
            _ => {}
        }
        if any && all {
            values.insert(handle);
        } else if constant_only(expression, all, any) {
            constants.insert(handle);
        }
    }
    values
}

/// Whether `expression` is made of constants alone, as `vec3(0.0)` is.
const fn constant_only(expression: &Ex, all: bool, any: bool) -> bool {
    all && !any && matches!(*expression, Ex::Compose { .. } | Ex::Splat { .. })
}
