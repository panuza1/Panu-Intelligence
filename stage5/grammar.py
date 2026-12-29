"""GBNF formal grammars for grammar-constrained PARC-IR decoding in llama.cpp."""

# Guarantees 100% syntactically valid Finite-Domain CSP models:
#   MODEL: VAR x 0 5; VAR y 0 6; ...; (COUNT | MIN expr | MAX expr | SUM expr)
# Eliminates 'mod' vs '%', 'expr; MIN', prose leakage, and malformed VAR syntax at the token level!
FINITE_CSP_GBNF = r'''
root       ::= "MODEL: " decls cons agg
decls      ::= decl ("; " decl)* "; "
decl       ::= "VAR " ident " " int " " int
cons       ::= con ("; " con)* "; "
con        ::= alldiff | cmp
alldiff    ::= "ALLDIFF(" ident ("," ws ident)+ ")"
cmp        ::= expr (ws relop ws expr)+
relop      ::= "<=" | ">=" | "!=" | "==" | "=" | "<" | ">"
agg        ::= "COUNT" | ("MIN " | "MAX " | "SUM ") expr
expr       ::= term (ws ("+" | "-") ws term)*
term       ::= factor (ws ("*" | "%") ws factor)*
factor     ::= atom ("^" [0-4])?
atom       ::= "(" expr ")" | "-" atom | int | ident
ident      ::= [a-z] [a-z0-9_]{0,10}
int        ::= "-"? [0-9]{1,5}
ws         ::= " "?
'''

# Guarantees 100% syntactically valid Number-Theory / Loop / Recurrence / Algebraic PARC-IR:
#   MODEL: [ident = expr; ]* ?expr
# Note: llama.cpp GBNF rule identifiers allow [a-z0-9-] (hyphens, NOT underscores).
NT_LOOP_GBNF = r'''
root      ::= "MODEL: " stmts "?" expr
stmts     ::= (assign "; ")*
assign    ::= ident ws "=" ws expr
expr      ::= or-expr
or-expr   ::= and-expr (" or " and-expr)*
and-expr  ::= cmp-expr (" and " cmp-expr)*
cmp-expr  ::= add-expr (ws relop ws add-expr)*
relop     ::= "==" | "!=" | "<=" | ">=" | "<" | ">"
add-expr  ::= mul-expr (ws ("+" | "-") ws mul-expr)*
mul-expr  ::= pow-expr (ws ("*" | "/" | "//" | "%") ws pow-expr)*
pow-expr  ::= atom ("^" int)?
atom      ::= loop-call | func-call | "(" expr ")" | "-" atom | int | ident
loop-call ::= ("sum_i" | "prod_i" | "count_i" | "min_i" | "max_i") "(" ident "," ws add-expr "," ws add-expr "," ws expr ")"
func-call ::= fname "(" expr ("," ws expr)* ")"
fname     ::= "modpow" | "pow" | "modinv" | "crt" | "recmod2" | "isprime" | "numdiv" | "sumdiv" | "totient" | "fibmod" | "gcd" | "lcm" | "comb" | "perm" | "fact" | "abs" | "min" | "max" | "floor" | "ceil" | "sqrt"
ident     ::= [a-z] [a-z0-9_]{0,12}
int       ::= "-"? [0-9]{1,8}
ws        ::= " "?
'''

# Unified PARC Grammar: lets the model choose between finite_csp (VAR ...) OR nt_loop/algebraic (?...)
# while guaranteeing 100% valid syntax in whichever backend it selects!
UNIFIED_PARC_GBNF = r'''
root        ::= "MODEL: " (finite-body | nt-body)
finite-body ::= f-decls f-cons f-agg
f-decls     ::= f-decl ("; " f-decl)* "; "
f-decl      ::= "VAR " ident " " int " " int
f-cons      ::= f-con ("; " f-con)* "; "
f-con       ::= "ALLDIFF(" ident ("," ws ident)+ ")" | f-expr (ws f-relop ws f-expr)+
f-relop     ::= "<=" | ">=" | "!=" | "==" | "=" | "<" | ">"
f-agg       ::= "COUNT" | ("MIN " | "MAX " | "SUM ") f-expr
f-expr      ::= f-term (ws ("+" | "-") ws f-term)*
f-term      ::= f-factor (ws ("*" | "%") ws f-factor)*
f-factor    ::= f-atom ("^" [0-4])?
f-atom      ::= "(" f-expr ")" | "-" f-atom | int | ident
nt-body     ::= (ident ws "=" ws n-expr "; ")* "?" n-expr
n-expr      ::= n-and (" or " n-and)*
n-and       ::= n-cmp (" and " n-cmp)*
n-cmp       ::= n-add (ws n-relop ws n-add)*
n-relop     ::= "==" | "!=" | "<=" | ">=" | "<" | ">"
n-add       ::= n-mul (ws ("+" | "-") ws n-mul)*
n-mul       ::= n-pow (ws ("*" | "/" | "//" | "%") ws n-pow)*
n-pow       ::= n-atom ("^" int)?
n-atom      ::= loop-call | func-call | "(" n-expr ")" | "-" n-atom | int | ident
loop-call   ::= ("sum_i" | "prod_i" | "count_i" | "min_i" | "max_i") "(" ident "," ws n-add "," ws n-add "," ws n-expr ")"
func-call   ::= fname "(" n-expr ("," ws n-expr)* ")"
fname       ::= "modpow" | "pow" | "modinv" | "crt" | "recmod2" | "isprime" | "numdiv" | "sumdiv" | "totient" | "fibmod" | "gcd" | "lcm" | "comb" | "perm" | "fact" | "abs" | "min" | "max" | "floor" | "ceil" | "sqrt"
ident       ::= [a-z] [a-z0-9_]{0,12}
int         ::= "-"? [0-9]{1,8}
ws          ::= " "?
'''
