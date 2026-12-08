import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { detailsText, FindingList } from './FindingList.jsx';

const findings = [
  { id: 'i1', severity: 'INFO', code: 'X', title: 'Info item', message: 'fyi' },
  { id: 'w1', severity: 'WARNING', code: 'LEAK', title: 'Possible leakage', message: 'check' },
  { id: 'b1', severity: 'BLOCKER', code: 'ONE_CLASS', title: 'Only one class', message: 'stop' },
];

describe('FindingList', () => {
  it('orders blockers first and labels severities', () => {
    render(<FindingList findings={findings} />);
    const items = screen.getAllByRole('listitem');
    expect(items[0]).toHaveTextContent('Blocker: cannot continue');
    expect(items[2]).toHaveTextContent('Info');
  });

  it('lets the user acknowledge warnings but never blockers', async () => {
    const onToggle = vi.fn();
    render(<FindingList findings={findings} acknowledged={[]} onToggleAcknowledge={onToggle} />);
    const boxes = screen.getAllByRole('checkbox');
    expect(boxes).toHaveLength(1);
    await userEvent.click(boxes[0]);
    expect(onToggle).toHaveBeenCalledWith('w1');
  });

  it('shows the risk level and lists higher risk first within a severity', () => {
    const leaks = [
      { id: 'l1', severity: 'INFO', code: 'LEAKAGE_X', title: 'Maybe', message: 'm', risk: 'low' },
      {
        id: 'm1',
        severity: 'WARNING',
        code: 'LEAKAGE_X',
        title: 'Medium',
        message: 'm',
        risk: 'medium',
      },
      {
        id: 'h1',
        severity: 'WARNING',
        code: 'LEAKAGE_X',
        title: 'High',
        message: 'm',
        risk: 'high',
      },
    ];
    render(<FindingList findings={leaks} />);
    const items = screen.getAllByRole('listitem');
    expect(items.map((i) => i.querySelector('strong').textContent)).toEqual([
      'High',
      'Medium',
      'Maybe',
    ]);
    expect(items[0]).toHaveTextContent('High risk');
    expect(items[2]).toHaveTextContent('Low risk: please check it');
  });

  it('renders HTML in titles as plain text', () => {
    const evil = [{ ...findings[0], title: '<img src=x onerror=alert(1)>' }];
    const { container } = render(<FindingList findings={evil} />);
    expect(container.querySelector('img')).toBeNull();
    expect(screen.getByText('<img src=x onerror=alert(1)>')).toBeInTheDocument();
  });
});

describe('detailsText', () => {
  it('summarises numeric details and ignores missing ones', () => {
    expect(detailsText({ count: 5, pct: 2.5, threshold: 0.3 })).toBe(
      '5 (2.5% of rows) · limit 30%',
    );
    expect(detailsText({ n_unique: 1 })).toBe('1 distinct values');
    expect(detailsText({ count: 12, threshold: 100 })).toBe('12 · limit 100');
    expect(detailsText({ threshold: 0.95 }, 'LEAKAGE_STRONG_PREDICTOR')).toBe('score limit 0.95');
    expect(detailsText({})).toBe('');
    expect(detailsText(undefined)).toBe('');
  });
});
