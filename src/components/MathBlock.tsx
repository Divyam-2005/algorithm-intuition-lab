import React, { useMemo } from 'react';
import katex from 'katex';
import { ErrorBoundary } from './ErrorBoundary';

interface MathBlockProps {
  latex: string;
  displayMode?: boolean;
  className?: string;
}

const MathRenderer: React.FC<MathBlockProps> = ({
  latex,
  displayMode = true,
  className = '',
}) => {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex, {
        throwOnError: false,
        displayMode,
        strict: false,
      });
    } catch {
      return null;
    }
  }, [latex, displayMode]);

  if (!html) {
    return (
      <code className={`font-mono text-xs text-cyan-300 ${className}`}>
        {latex}
      </code>
    );
  }

  return (
    <span
      className={
        displayMode
          ? `block overflow-x-auto py-1 text-slate-100 ${className}`
          : `inline-block align-middle text-slate-100 ${className}`
      }
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};

export const MathBlock: React.FC<MathBlockProps> = (props) => (
  <ErrorBoundary scopeName="KaTeX Math">
    <MathRenderer {...props} />
  </ErrorBoundary>
);
