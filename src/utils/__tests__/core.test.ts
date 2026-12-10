import { describe, expect, it } from 'vitest';
import { compileExpression } from '../../engine/mathEngine';
import { parseDataText } from '../dataImporter';
import { parseNumericMatrix } from '../../components/MatrixPastePopover';
import { generatePythonCode } from '../../codegen/pythonGenerator';

describe('mathEngine.compileExpression', () => {
  it('evaluates arithmetic, implicit multiplication, and trig/exp functions accurately', () => {
    const linear = compileExpression('2x + 3');
    expect(linear.error).toBeNull();
    expect(linear.evaluate({ x: 4 })).toBeCloseTo(11, 8);

    const trigExp = compileExpression('exp(-0.5 * x) * cos(pi * x) + sin(0)');
    expect(trigExp.error).toBeNull();
    expect(trigExp.evaluate({ x: 0 })).toBeCloseTo(1, 8);
    expect(trigExp.evaluate({ x: 1 })).toBeCloseTo(-Math.exp(-0.5), 8);
  });

  it('handles domain errors cleanly with NaN and rejects unsafe or invalid expressions', () => {
    const sqrtExpr = compileExpression('sqrt(x)');
    expect(sqrtExpr.error).toBeNull();
    expect(Number.isNaN(sqrtExpr.evaluate({ x: -4 }))).toBe(true);

    const unsafe = compileExpression('window.alert(1)');
    expect(unsafe.error).not.toBeNull();
    expect(Number.isNaN(unsafe.evaluate({ x: 1 }))).toBe(true);

    const empty = compileExpression('   ');
    expect(empty.error).not.toBeNull();
  });
});

describe('dataImporter.parseDataText & MatrixPastePopover.parseNumericMatrix', () => {
  it('parses CSV text with headers and numeric columns', () => {
    const csv = 'x1,x2,label\n1.5,-0.5,1\n-2.0,3.25,0\n0.0,0.5,1';
    const parsed = parseDataText(csv, 'sample.csv');
    expect(parsed.columns).toEqual(['x1', 'x2', 'label']);
    expect(parsed.numericColumns).toContain('x1');
    expect(parsed.numericColumns).toContain('x2');
    expect(parsed.rows).toHaveLength(3);
    expect(parsed.rows[0]?.x1).toBeCloseTo(1.5, 6);
    expect(parsed.rows[1]?.label).toBe(0);
  });

  it('parses JSON feature/label payloads', () => {
    const json = JSON.stringify({
      featureNames: ['f1', 'f2'],
      features: [
        [0.2, 0.8],
        [0.9, 0.1],
      ],
      labels: [0, 1],
    });
    const parsed = parseDataText(json, 'data.json');
    expect(parsed.columns).toEqual(['f1', 'f2', 'label']);
    expect(parsed.rows).toHaveLength(2);
    expect(parsed.rows[1]?.f1).toBeCloseTo(0.9, 6);
  });

  it('parses NumPy and MATLAB 2x2 matrices safely', () => {
    const numpyMat = parseNumericMatrix('[[2, -1], [1, 3]]');
    expect(numpyMat.rows).toEqual([
      [2, -1],
      [1, 3],
    ]);

    const matlabMat = parseNumericMatrix('2 -1; 1 3');
    expect(matlabMat.rows).toEqual([
      [2, -1],
      [1, 3],
    ]);
  });
});

describe('pythonGenerator.generatePythonCode', () => {
  it('generates valid non-empty Python code and filenames for all 20 labs', () => {
    const seenFilenames = new Set<string>();
    for (let labId = 1; labId <= 20; labId++) {
      const result = generatePythonCode(labId, {});
      expect(result.filename.endsWith('.py')).toBe(true);
      expect(seenFilenames.has(result.filename)).toBe(false);
      seenFilenames.add(result.filename);
      expect(['NumPy', 'SciPy', 'Scikit-Learn', 'PyTorch']).toContain(result.library);
      expect(result.title.trim().length).toBeGreaterThan(3);
      expect(result.code.trim().length).toBeGreaterThan(80);
      expect(result.code).toContain('import ');
    }
  });
});
