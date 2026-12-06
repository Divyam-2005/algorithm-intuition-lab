import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface ErrorBoundaryProps {
  children: React.ReactNode;
  scopeName?: string;
  onReset?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error.message || 'An unexpected rendering or numerical error occurred.',
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error(`[ErrorBoundary:${this.props.scopeName ?? 'Root'}]`, error, info);
  }

  handleReset = (): void => {
    this.setState({ hasError: false, errorMessage: '' });
    this.props.onReset?.();
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="flex flex-col items-center justify-center w-full h-full min-h-[320px] p-6 bg-[#090D16] text-slate-200 border border-rose-500/30 rounded-xl">
          <div className="flex items-center justify-center w-12 h-12 rounded-full bg-rose-500/15 border border-rose-500/40 mb-4">
            <AlertTriangle className="w-6 h-6 text-rose-400" />
          </div>
          <h2 className="text-base font-semibold text-white mb-1">
            {this.props.scopeName ? `${this.props.scopeName} Recovered from Error` : 'Application Error'}
          </h2>
          <p className="text-xs text-slate-400 max-w-md text-center mb-4 font-mono bg-[#111827] px-3 py-2 rounded-lg border border-[#1F2937]">
            {this.state.errorMessage}
          </p>
          <button
            type="button"
            onClick={this.handleReset}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 border border-cyan-500/40 text-xs font-medium transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Current Lab
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
