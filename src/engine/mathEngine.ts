export type ASTNode =
  | { type: 'number'; value: number }
  | { type: 'variable'; name: string }
  | { type: 'unary'; op: '+' | '-'; arg: ASTNode }
  | { type: 'binary'; op: '+' | '-' | '*' | '/' | '^' | '%'; left: ASTNode; right: ASTNode }
  | { type: 'call'; name: string; args: ASTNode[] };

export interface CompiledExpression {
  source: string;
  ast: ASTNode | null;
  error: string | null;
  variables: string[];
  evaluate: (scope: Record<string, number>) => number;
}

type TokenType = 'number' | 'ident' | 'op' | 'lparen' | 'rparen' | 'comma';

interface Token {
  type: TokenType;
  value: string;
  pos: number;
}

export const MATH_CONSTANTS: Record<string, number> = {
  pi: Math.PI,
  e: Math.E,
  tau: Math.PI * 2,
  phi: (1 + Math.sqrt(5)) / 2,
};

function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

export const MATH_FUNCTIONS: Record<string, (...args: number[]) => number> = {
  sin: (x) => Math.sin(x),
  cos: (x) => Math.cos(x),
  tan: (x) => Math.tan(x),
  asin: (x) => Math.asin(x),
  acos: (x) => Math.acos(x),
  atan: (x) => Math.atan(x),
  atan2: (y, x) => Math.atan2(y, x),
  sinh: (x) => Math.sinh(x),
  cosh: (x) => Math.cosh(x),
  tanh: (x) => Math.tanh(x),
  exp: (x) => Math.exp(x),
  ln: (x) => (x <= 0 ? NaN : Math.log(x)),
  log: (x, base) => {
    if (x <= 0) return NaN;
    if (base !== undefined) {
      if (base <= 0 || base === 1) return NaN;
      return Math.log(x) / Math.log(base);
    }
    return Math.log10(x);
  },
  log2: (x) => (x <= 0 ? NaN : Math.log2(x)),
  sqrt: (x) => (x < 0 ? NaN : Math.sqrt(x)),
  cbrt: (x) => Math.cbrt(x),
  abs: (x) => Math.abs(x),
  sign: (x) => Math.sign(x),
  floor: (x) => Math.floor(x),
  ceil: (x) => Math.ceil(x),
  round: (x) => Math.round(x),
  min: (...args) => (args.length === 0 ? NaN : Math.min(...args)),
  max: (...args) => (args.length === 0 ? NaN : Math.max(...args)),
  sigmoid: (x) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, x)))),
  relu: (x) => (Number.isNaN(x) ? NaN : Math.max(0, x)),
  softplus: (x) => (x > 40 ? x : Math.log1p(Math.exp(x))),
  erf: (x) => erfApprox(x),
};

const FUNCTION_ARITY: Record<string, [number, number]> = {
  sin: [1, 1],
  cos: [1, 1],
  tan: [1, 1],
  asin: [1, 1],
  acos: [1, 1],
  atan: [1, 1],
  atan2: [2, 2],
  sinh: [1, 1],
  cosh: [1, 1],
  tanh: [1, 1],
  exp: [1, 1],
  ln: [1, 1],
  log: [1, 2],
  log2: [1, 1],
  sqrt: [1, 1],
  cbrt: [1, 1],
  abs: [1, 1],
  sign: [1, 1],
  floor: [1, 1],
  ceil: [1, 1],
  round: [1, 1],
  min: [1, 16],
  max: [1, 16],
  sigmoid: [1, 1],
  relu: [1, 1],
  softplus: [1, 1],
  erf: [1, 1],
};

function isDigit(ch: string): boolean {
  return ch >= '0' && ch <= '9';
}

function isIdentStart(ch: string): boolean {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch === '_';
}

function isIdentPart(ch: string): boolean {
  return isIdentStart(ch) || isDigit(ch);
}

/**
 * Splits a coefficient + function/symbol string if needed during tokenization,
 * e.g. `2x` is already tokenized as number `2` then ident `x`.
 * Here we also handle unicode aliases like `π` -> `pi`, `θ` -> `theta`, `−` -> `-`.
 */
function normalizeSource(raw: string): string {
  return raw
    .replace(/π/g, 'pi')
    .replace(/τ/g, 'tau')
    .replace(/φ/g, 'phi')
    .replace(/θ/g, 'theta')
    .replace(/−/g, '-')
    .replace(/×/g, '*')
    .replace(/÷/g, '/');
}

export function tokenize(input: string): Token[] {
  const src = normalizeSource(input);
  const rawTokens: Token[] = [];
  let i = 0;

  while (i < src.length) {
    const ch = src[i]!;
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
      i++;
      continue;
    }

    if (isDigit(ch) || (ch === '.' && i + 1 < src.length && isDigit(src[i + 1]!))) {
      const start = i;
      let hasDot = ch === '.';
      i++;
      while (i < src.length) {
        const c = src[i]!;
        if (isDigit(c)) {
          i++;
        } else if (c === '.' && !hasDot) {
          hasDot = true;
          i++;
        } else {
          break;
        }
      }
      // Scientific notation e.g. 1e-5, 2.5e3 (only if followed by digits or +/- digits)
      if (i < src.length && (src[i] === 'e' || src[i] === 'E')) {
        const next1 = src[i + 1];
        const next2 = src[i + 2];
        if (
          (next1 !== undefined && isDigit(next1)) ||
          ((next1 === '+' || next1 === '-') && next2 !== undefined && isDigit(next2))
        ) {
          i++;
          if (src[i] === '+' || src[i] === '-') i++;
          while (i < src.length && isDigit(src[i]!)) i++;
        }
      }
      rawTokens.push({ type: 'number', value: src.slice(start, i), pos: start });
      continue;
    }

    if (isIdentStart(ch)) {
      const start = i;
      i++;
      while (i < src.length && isIdentPart(src[i]!)) {
        i++;
      }
      const ident = src.slice(start, i);
      rawTokens.push({ type: 'ident', value: ident, pos: start });
      continue;
    }

    if (ch === '+' || ch === '-' || ch === '*' || ch === '/' || ch === '^' || ch === '%') {
      rawTokens.push({ type: 'op', value: ch, pos: i });
      i++;
      continue;
    }

    if (ch === '(') {
      rawTokens.push({ type: 'lparen', value: ch, pos: i });
      i++;
      continue;
    }
    if (ch === ')') {
      rawTokens.push({ type: 'rparen', value: ch, pos: i });
      i++;
      continue;
    }
    if (ch === ',') {
      rawTokens.push({ type: 'comma', value: ch, pos: i });
      i++;
      continue;
    }

    throw new Error(`Unexpected character '${ch}' at position ${i}`);
  }

  // Insert implicit multiplication tokens
  const tokens: Token[] = [];
  for (let idx = 0; idx < rawTokens.length; idx++) {
    const curr = rawTokens[idx]!;
    if (idx > 0) {
      const prev = rawTokens[idx - 1]!;
      const prevIsVal =
        prev.type === 'number' || prev.type === 'ident' || prev.type === 'rparen';
      const currIsVal =
        curr.type === 'number' || curr.type === 'ident' || curr.type === 'lparen';

      const prevIsFunctionCall =
        prev.type === 'ident' &&
        curr.type === 'lparen' &&
        Object.prototype.hasOwnProperty.call(MATH_FUNCTIONS, prev.value.toLowerCase());

      if (prevIsVal && currIsVal && !prevIsFunctionCall) {
        tokens.push({ type: 'op', value: '*', pos: curr.pos });
      }
    }
    tokens.push(curr);
  }

  return tokens;
}

class Parser {
  private pos = 0;
  private readonly tokens: Token[];

  constructor(tokens: Token[]) {
    this.tokens = tokens;
  }

  private peek(): Token | undefined {
    return this.tokens[this.pos];
  }

  private consume(): Token {
    const tok = this.tokens[this.pos];
    if (!tok) throw new Error('Unexpected end of expression');
    this.pos++;
    return tok;
  }

  parse(): ASTNode {
    if (this.tokens.length === 0) {
      throw new Error('Empty expression');
    }
    const expr = this.parseAddSub();
    if (this.pos < this.tokens.length) {
      const extra = this.tokens[this.pos]!;
      throw new Error(`Unexpected token '${extra.value}' at position ${extra.pos}`);
    }
    return expr;
  }

  private parseAddSub(): ASTNode {
    let left = this.parseMulDiv();
    while (true) {
      const tok = this.peek();
      if (tok && tok.type === 'op' && (tok.value === '+' || tok.value === '-')) {
        this.consume();
        const right = this.parseMulDiv();
        left = { type: 'binary', op: tok.value, left, right };
      } else {
        break;
      }
    }
    return left;
  }

  private parseMulDiv(): ASTNode {
    let left = this.parseUnary();
    while (true) {
      const tok = this.peek();
      if (tok && tok.type === 'op' && (tok.value === '*' || tok.value === '/' || tok.value === '%')) {
        this.consume();
        const right = this.parseUnary();
        left = { type: 'binary', op: tok.value, left, right };
      } else {
        break;
      }
    }
    return left;
  }

  private parseUnary(): ASTNode {
    const tok = this.peek();
    if (tok && tok.type === 'op' && (tok.value === '+' || tok.value === '-')) {
      this.consume();
      const arg = this.parseUnary();
      return { type: 'unary', op: tok.value, arg };
    }
    return this.parsePower();
  }

  private parsePower(): ASTNode {
    const base = this.parsePrimary();
    const tok = this.peek();
    if (tok && tok.type === 'op' && tok.value === '^') {
      this.consume();
      // Right-associative; allows negative exponent like x^-2
      const exponent = this.parseUnary();
      return { type: 'binary', op: '^', left: base, right: exponent };
    }
    return base;
  }

  private parsePrimary(): ASTNode {
    const tok = this.peek();
    if (!tok) throw new Error('Unexpected end of expression');

    if (tok.type === 'number') {
      this.consume();
      const val = Number(tok.value);
      if (!Number.isFinite(val)) {
        throw new Error(`Invalid number '${tok.value}'`);
      }
      return { type: 'number', value: val };
    }

    if (tok.type === 'ident') {
      this.consume();
      const lower = tok.value.toLowerCase();
      const next = this.peek();
      if (next && next.type === 'lparen' && Object.prototype.hasOwnProperty.call(MATH_FUNCTIONS, lower)) {
        this.consume(); // '('
        const args: ASTNode[] = [];
        const closeCheck = this.peek();
        if (closeCheck && closeCheck.type === 'rparen') {
          throw new Error(`Function '${lower}' requires arguments`);
        }
        args.push(this.parseAddSub());
        while (this.peek()?.type === 'comma') {
          this.consume();
          args.push(this.parseAddSub());
        }
        const close = this.peek();
        if (!close || close.type !== 'rparen') {
          throw new Error(`Missing closing ')' for function '${lower}'`);
        }
        this.consume();
        const arity = FUNCTION_ARITY[lower];
        if (arity && (args.length < arity[0] || args.length > arity[1])) {
          throw new Error(
            `Function '${lower}' expects ${arity[0] === arity[1] ? arity[0] : `${arity[0]}..${arity[1]}`} argument(s)`
          );
        }
        return { type: 'call', name: lower, args };
      }

      // Check if user wrote an unknown function with parentheses
      if (next && next.type === 'lparen') {
        throw new Error(`Unknown function '${tok.value}'`);
      }

      if (Object.prototype.hasOwnProperty.call(MATH_CONSTANTS, lower)) {
        return { type: 'number', value: MATH_CONSTANTS[lower]! };
      }
      return { type: 'variable', name: tok.value };
    }

    if (tok.type === 'lparen') {
      this.consume();
      const inner = this.parseAddSub();
      const close = this.peek();
      if (!close || close.type !== 'rparen') {
        throw new Error(`Unmatched '(' at position ${tok.pos}`);
      }
      this.consume();
      return inner;
    }

    throw new Error(`Unexpected token '${tok.value}' at position ${tok.pos}`);
  }
}

export function collectVariables(node: ASTNode, out = new Set<string>()): Set<string> {
  switch (node.type) {
    case 'number':
      return out;
    case 'variable':
      out.add(node.name);
      return out;
    case 'unary':
      return collectVariables(node.arg, out);
    case 'binary':
      collectVariables(node.left, out);
      collectVariables(node.right, out);
      return out;
    case 'call':
      for (const a of node.args) collectVariables(a, out);
      return out;
  }
}

export function evaluateAST(node: ASTNode, scope: Record<string, number>): number {
  let result: number;
  switch (node.type) {
    case 'number':
      result = node.value;
      break;
    case 'variable': {
      const val = scope[node.name];
      if (val === undefined) return NaN;
      result = val;
      break;
    }
    case 'unary': {
      const v = evaluateAST(node.arg, scope);
      result = node.op === '-' ? -v : v;
      break;
    }
    case 'binary': {
      const l = evaluateAST(node.left, scope);
      if (Number.isNaN(l)) return NaN;
      const r = evaluateAST(node.right, scope);
      if (Number.isNaN(r)) return NaN;
      switch (node.op) {
        case '+':
          result = l + r;
          break;
        case '-':
          result = l - r;
          break;
        case '*':
          result = l * r;
          break;
        case '/':
          if (r === 0) return NaN;
          result = l / r;
          break;
        case '%':
          if (r === 0) return NaN;
          result = l % r;
          break;
        case '^':
          result = Math.pow(l, r);
          break;
      }
      break;
    }
    case 'call': {
      const fn = MATH_FUNCTIONS[node.name];
      if (!fn) return NaN;
      const args: number[] = [];
      for (let i = 0; i < node.args.length; i++) {
        const av = evaluateAST(node.args[i]!, scope);
        if (Number.isNaN(av)) return NaN;
        args.push(av);
      }
      result = fn(...args);
      break;
    }
  }
  return Number.isFinite(result) ? result : NaN;
}

/**
 * Strips optional assignment prefixes like `y = `, `f(x) = `, `z = `, `r = `, `f(x,y) = `
 * or converts `LHS = RHS` into `(LHS) - (RHS)` when `asImplicitZero` is true.
 */
export function prepareEquationExpression(raw: string, asImplicitZero = false): string {
  const trimmed = raw.trim();
  const eqIdx = trimmed.indexOf('=');
  if (eqIdx === -1) return trimmed;

  const lhs = trimmed.slice(0, eqIdx).trim();
  const rhs = trimmed.slice(eqIdx + 1).trim();
  if (!rhs) return lhs;

  if (asImplicitZero) {
    // If lhs is just "0", return rhs; if rhs is "0", return lhs
    if (lhs === '0') return rhs;
    if (rhs === '0') return lhs;
    // Strip explicit f(x,y) = ... if someone wrote f(x,y) = ...
    if (/^[a-zA-Z_]\w*\s*\([^)]*\)$/.test(lhs) || lhs === 'z') {
      return rhs;
    }
    return `(${lhs}) - (${rhs})`;
  }

  // Explicit assignment forms like y = ..., z = ..., r = ..., f(x) = ..., f(x, y) = ...
  if (/^(y|z|r|x|P|Q|[a-zA-Z_]\w*\([^)]*\))$/i.test(lhs)) {
    return rhs;
  }
  return `(${lhs}) - (${rhs})`;
}

export function compileExpression(raw: string, asImplicitZero = false): CompiledExpression {
  const source = prepareEquationExpression(raw, asImplicitZero);
  if (!source.trim()) {
    return {
      source,
      ast: null,
      error: 'Enter a mathematical expression',
      variables: [],
      evaluate: () => NaN,
    };
  }
  try {
    const tokens = tokenize(source);
    const parser = new Parser(tokens);
    const ast = parser.parse();
    const vars = Array.from(collectVariables(ast));
    return {
      source,
      ast,
      error: null,
      variables: vars,
      evaluate: (scope) => evaluateAST(ast, scope),
    };
  } catch (err) {
    return {
      source,
      ast: null,
      error: err instanceof Error ? err.message : 'Parse error',
      variables: [],
      evaluate: () => NaN,
    };
  }
}

export function detectFreeParameters(
  expressions: CompiledExpression[],
  coordVars: string[]
): string[] {
  const coordSet = new Set(coordVars);
  const free = new Set<string>();
  for (const expr of expressions) {
    for (const v of expr.variables) {
      if (!coordSet.has(v) && !Object.prototype.hasOwnProperty.call(MATH_CONSTANTS, v.toLowerCase())) {
        free.add(v);
      }
    }
  }
  return Array.from(free);
}

// --- Numerical Calculus Helpers ---

export function derivative1D(
  fn: (x: number) => number,
  x: number,
  h = 1e-5
): number {
  const f1 = fn(x + h);
  const f0 = fn(x - h);
  if (!Number.isFinite(f1) || !Number.isFinite(f0)) return NaN;
  const d = (f1 - f0) / (2 * h);
  return Number.isFinite(d) ? d : NaN;
}

export function partialX(
  fn: (x: number, y: number) => number,
  x: number,
  y: number,
  h = 1e-5
): number {
  const f1 = fn(x + h, y);
  const f0 = fn(x - h, y);
  if (!Number.isFinite(f1) || !Number.isFinite(f0)) return NaN;
  const d = (f1 - f0) / (2 * h);
  return Number.isFinite(d) ? d : NaN;
}

export function partialY(
  fn: (x: number, y: number) => number,
  x: number,
  y: number,
  h = 1e-5
): number {
  const f1 = fn(x, y + h);
  const f0 = fn(x, y - h);
  if (!Number.isFinite(f1) || !Number.isFinite(f0)) return NaN;
  const d = (f1 - f0) / (2 * h);
  return Number.isFinite(d) ? d : NaN;
}

export function gradient2D(
  fn: (x: number, y: number) => number,
  x: number,
  y: number,
  h = 1e-5
): { gx: number; gy: number } {
  return {
    gx: partialX(fn, x, y, h),
    gy: partialY(fn, x, y, h),
  };
}

export function jacobian2D(
  pFn: (x: number, y: number) => number,
  qFn: (x: number, y: number) => number,
  x: number,
  y: number,
  h = 1e-5
): [[number, number], [number, number]] {
  return [
    [partialX(pFn, x, y, h), partialY(pFn, x, y, h)],
    [partialX(qFn, x, y, h), partialY(qFn, x, y, h)],
  ];
}

export function simpsonIntegral(
  fn: (x: number) => number,
  a: number,
  b: number,
  subintervals = 160
): number {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
  if (a === b) return 0;
  const n = subintervals % 2 === 0 ? subintervals : subintervals + 1;
  const h = (b - a) / n;
  let sum = 0;
  for (let i = 0; i <= n; i++) {
    const x = a + i * h;
    const y = fn(x);
    if (!Number.isFinite(y)) return NaN;
    const weight = i === 0 || i === n ? 1 : i % 2 === 1 ? 4 : 2;
    sum += weight * y;
  }
  const result = (h / 3) * sum;
  return Number.isFinite(result) ? result : NaN;
}
