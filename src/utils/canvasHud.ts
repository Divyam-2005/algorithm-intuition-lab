import { getCanvasTheme } from './canvasTheme';

export interface HudPillOptions {
  x: number;
  y: number;
  text: string;
  font?: string;
  bg?: string;
  border?: string;
  color?: string;
  padX?: number;
  height?: number;
  maxWidth?: number;
  canvasWidth?: number;
  radius?: number;
  dotColor?: string;
}

export interface HudBoxBounds {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type HudLegendSwatch = 'line' | 'dashed' | 'dot' | 'square';

export interface HudLegendItem {
  label: string;
  color: string;
  swatch?: HudLegendSwatch;
  lineWidth?: number;
}

export interface HudLegendOptions {
  x: number;
  y: number;
  items: HudLegendItem[];
  font?: string;
  bg?: string;
  border?: string;
  textColor?: string;
  padX?: number;
  height?: number;
  gap?: number;
  canvasWidth?: number;
  radius?: number;
  layout?: 'horizontal' | 'vertical';
  rowHeight?: number;
}

function fitTextToWidth(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxTextWidth: number
): string {
  if (maxTextWidth <= 8) return '';
  if (ctx.measureText(text).width <= maxTextWidth) return text;
  const ellipsis = '…';
  let trimmed = text;
  while (trimmed.length > 1 && ctx.measureText(trimmed + ellipsis).width > maxTextWidth) {
    trimmed = trimmed.slice(0, -1);
  }
  return trimmed + ellipsis;
}

/**
 * Draws a self-measuring rounded HUD pill on the canvas.
 * Wraps all context mutations in ctx.save()/ctx.restore() and clamps x inside [8, canvasWidth - width - 8].
 */
export function drawHudPill(
  ctx: CanvasRenderingContext2D,
  opts: HudPillOptions
): HudBoxBounds {
  const palette = getCanvasTheme();
  const font = opts.font ?? '600 11px ui-sans-serif, system-ui, -apple-system, sans-serif';
  const bg = opts.bg ?? palette.panelOverlay;
  const border = opts.border ?? palette.panelBorder;
  const color = opts.color ?? palette.textPrimary;
  const padX = opts.padX ?? 10;
  const height = opts.height ?? 24;
  const radius = opts.radius ?? 8;
  const dotExtra = opts.dotColor ? 12 : 0;

  ctx.save();
  try {
    ctx.font = font;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.setLineDash([]);

    const availableMaxWidth =
      opts.maxWidth ??
      (opts.canvasWidth !== undefined ? Math.max(40, opts.canvasWidth - 16) : undefined);

    let displayText = opts.text;
    let textWidth = ctx.measureText(displayText).width;
    let boxWidth = Math.ceil(textWidth + padX * 2 + dotExtra);

    if (availableMaxWidth !== undefined && boxWidth > availableMaxWidth) {
      const maxTextW = Math.max(12, availableMaxWidth - padX * 2 - dotExtra);
      displayText = fitTextToWidth(ctx, opts.text, maxTextW);
      textWidth = ctx.measureText(displayText).width;
      boxWidth = Math.min(availableMaxWidth, Math.ceil(textWidth + padX * 2 + dotExtra));
    }

    let drawX = opts.x;
    if (opts.canvasWidth !== undefined) {
      const maxX = Math.max(8, opts.canvasWidth - boxWidth - 8);
      drawX = Math.min(Math.max(8, drawX), maxX);
    }

    ctx.fillStyle = bg;
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(drawX, opts.y, boxWidth, height, radius);
    ctx.fill();
    ctx.stroke();

    const midY = opts.y + height * 0.5 + 0.5;
    if (opts.dotColor) {
      ctx.fillStyle = opts.dotColor;
      ctx.beginPath();
      ctx.arc(drawX + padX + 3, opts.y + height * 0.5, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = color;
    ctx.fillText(displayText, drawX + padX + dotExtra, midY);

    return { x: drawX, y: opts.y, width: boxWidth, height };
  } finally {
    ctx.restore();
  }
}

/**
 * Draws a self-measuring HUD legend box with swatch indicators (line, dashed, dot, square).
 * Isolates all canvas state in ctx.save()/ctx.restore() and prevents swatch/text overlap.
 */
export function drawHudLegend(
  ctx: CanvasRenderingContext2D,
  opts: HudLegendOptions
): HudBoxBounds {
  if (opts.items.length === 0) {
    return { x: opts.x, y: opts.y, width: 0, height: 0 };
  }

  const palette = getCanvasTheme();
  const font = opts.font ?? '500 11px ui-sans-serif, system-ui, -apple-system, sans-serif';
  const bg = opts.bg ?? palette.panelOverlay;
  const border = opts.border ?? palette.panelBorder;
  const textColor = opts.textColor ?? palette.textSecondary;
  const padX = opts.padX ?? 10;
  const height = opts.height ?? 24;
  const gap = opts.gap ?? 14;
  const radius = opts.radius ?? 8;
  const layout = opts.layout ?? 'horizontal';
  const rowHeight = opts.rowHeight ?? 18;
  const swatchGap = 6;

  ctx.save();
  try {
    ctx.font = font;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.setLineDash([]);

    const measured = opts.items.map((item) => {
      const swatch = item.swatch ?? 'line';
      const swatchW = swatch === 'dot' ? 8 : swatch === 'square' ? 9 : 16;
      const textW = ctx.measureText(item.label).width;
      return {
        item,
        swatch,
        swatchW,
        textW,
        itemW: swatchW + swatchGap + textW,
      };
    });

    const boxWidth =
      layout === 'horizontal'
        ? Math.ceil(
            padX * 2 +
              measured.reduce((acc, m) => acc + m.itemW, 0) +
              Math.max(0, measured.length - 1) * gap
          )
        : Math.ceil(padX * 2 + Math.max(...measured.map((m) => m.itemW)));

    const boxHeight =
      layout === 'horizontal'
        ? height
        : Math.ceil(10 + measured.length * rowHeight);

    let drawX = opts.x;
    if (opts.canvasWidth !== undefined) {
      const maxX = Math.max(8, opts.canvasWidth - boxWidth - 8);
      drawX = Math.min(Math.max(8, drawX), maxX);
    }

    ctx.fillStyle = bg;
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(drawX, opts.y, boxWidth, boxHeight, radius);
    ctx.fill();
    ctx.stroke();

    const drawSwatch = (
      swatch: HudLegendSwatch,
      color: string,
      sx: number,
      cy: number,
      sw: number,
      lineWidth = 2.2
    ) => {
      ctx.save();
      ctx.fillStyle = color;
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      if (swatch === 'dot') {
        ctx.beginPath();
        ctx.arc(sx + sw * 0.5, cy, 3.6, 0, Math.PI * 2);
        ctx.fill();
      } else if (swatch === 'square') {
        ctx.beginPath();
        ctx.roundRect(sx, cy - 4, sw, 8, 2);
        ctx.fill();
      } else {
        if (swatch === 'dashed') {
          ctx.setLineDash([4, 3]);
        } else {
          ctx.setLineDash([]);
        }
        ctx.beginPath();
        ctx.moveTo(sx, cy);
        ctx.lineTo(sx + sw, cy);
        ctx.stroke();
      }
      ctx.restore();
    };

    if (layout === 'horizontal') {
      let curX = drawX + padX;
      const cy = opts.y + boxHeight * 0.5;
      for (const m of measured) {
        drawSwatch(m.swatch, m.item.color, curX, cy, m.swatchW, m.item.lineWidth);
        ctx.fillStyle = textColor;
        ctx.fillText(m.item.label, curX + m.swatchW + swatchGap, cy + 0.5);
        curX += m.itemW + gap;
      }
    } else {
      measured.forEach((m, idx) => {
        const cy = opts.y + 5 + idx * rowHeight + rowHeight * 0.5;
        drawSwatch(m.swatch, m.item.color, drawX + padX, cy, m.swatchW, m.item.lineWidth);
        ctx.fillStyle = textColor;
        ctx.fillText(m.item.label, drawX + padX + m.swatchW + swatchGap, cy + 0.5);
      });
    }

    return { x: drawX, y: opts.y, width: boxWidth, height: boxHeight };
  } finally {
    ctx.restore();
  }
}
