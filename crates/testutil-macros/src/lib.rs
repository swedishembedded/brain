// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `#[brain_testutil::test]`: a `#[test]` for a test binary that is its own harness.
//!
//! Swedish Embedded AB implements test infrastructure that gives every test binary the same command line for its
//! device and its inputs, for its clients. If your team needs expertise in custom Rust test harnesses, you can
//! procure our services by sending an email to info@swedishembedded.com.
//!
//! A `[[test]]` target with `harness = false` has no libtest to collect `#[test]` functions, so this attribute
//! does it: it keeps the function as written and registers it with `brain_testutil::harness` when the binary
//! loads. `#[ignore]` and `#[should_panic]` on the function mean what they mean to libtest, and a `#[cfg]` on it
//! removes the registration along with the function. The proc-macro has no dependencies: it reads only the
//! attributes and the name it needs.

use proc_macro::{Delimiter, TokenStream, TokenTree};

/// Registers the function with the harness of the binary it is in.
///
/// # Panics
/// At compile time, when applied to anything but a free function.
#[proc_macro_attribute]
pub fn test(attr: TokenStream, item: TokenStream) -> TokenStream {
    assert!(attr.is_empty(), "#[brain_testutil::test] takes no arguments");
    let tokens: Vec<TokenTree> = item.clone().into_iter().collect();
    let mut kept_cfgs = String::new();
    let mut ignored = false;
    let mut should_panic = "::brain_testutil::harness::ShouldPanic::No".to_string();
    let mut i = 0;
    // Leading attributes: `#` followed by a `[...]` group.
    while let (Some(TokenTree::Punct(p)), Some(TokenTree::Group(g))) = (tokens.get(i), tokens.get(i + 1)) {
        if p.as_char() != '#' || g.delimiter() != Delimiter::Bracket {
            break;
        }
        let inner: Vec<TokenTree> = g.stream().into_iter().collect();
        match inner.first() {
            Some(TokenTree::Ident(id)) if id.to_string() == "ignore" => ignored = true,
            Some(TokenTree::Ident(id)) if id.to_string() == "should_panic" => should_panic = should_panic_of(&inner),
            Some(TokenTree::Ident(id)) if id.to_string() == "cfg" => kept_cfgs.push_str(&format!("#{g} ")),
            _ => {}
        }
        i += 2;
    }
    let fn_at = tokens[i..]
        .iter()
        .position(|t| matches!(t, TokenTree::Ident(id) if id.to_string() == "fn"))
        .map(|p| p + i)
        .expect("#[brain_testutil::test] applies to a function");
    let name = match tokens.get(fn_at + 1) {
        Some(TokenTree::Ident(id)) => id.to_string(),
        _ => panic!("#[brain_testutil::test]: no function name"),
    };
    let registration: TokenStream = format!(
        "{kept_cfgs} const _: () = {{ \
            fn run() {{ ::brain_testutil::harness::Outcome::finish({name}()) }} \
            ::brain_testutil::register_test!(module_path!(), \"{name}\", run, {ignored}, {should_panic}); \
        }};"
    )
    .parse()
    .expect("registration tokens");
    let mut out = item;
    out.extend(registration);
    out
}

/// The `ShouldPanic` expression for a `should_panic` attribute body, `should_panic` or
/// `should_panic(expected = "text")`.
fn should_panic_of(attr: &[TokenTree]) -> String {
    let Some(TokenTree::Group(args)) = attr.get(1) else {
        return "::brain_testutil::harness::ShouldPanic::Yes".into();
    };
    let expected = args.stream().into_iter().find_map(|t| match t {
        TokenTree::Literal(l) => Some(l.to_string()),
        _ => None,
    });
    match expected {
        Some(text) => format!("::brain_testutil::harness::ShouldPanic::WithMessage({text})"),
        None => "::brain_testutil::harness::ShouldPanic::Yes".into(),
    }
}
