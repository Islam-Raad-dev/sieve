import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { api, ApiError } from '../../api/client.js';
import mockConfig from '../../api/mocks/config.json';
import mockSession from '../../api/mocks/session.json';
import SetupPage, { piiColumns, toConfigRequest } from './SetupPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

const SESSION = '0123456789abcdef0123456789abcdef';
const COLUMNS = mockSession.inspection.column_info.map((c) => c.name);

function renderPage(sessionId = SESSION) {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={sessionId}>
        <SetupPage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

const featureGroup = () => screen.getByRole('group', { name: /may the model use/ });
const personalGroup = () => screen.getByRole('group', { name: /hold personal data/ });

async function fillRequired() {
  await userEvent.selectOptions(await screen.findByLabelText(/column says whether/), 'converted');
  await userEvent.type(screen.getByLabelText(/When will you use/), 'before the first call');
}

describe('SetupPage', () => {
  beforeEach(() => vi.clearAllMocks());

  it('offers the dataset columns as target choices', async () => {
    renderPage();
    const select = await screen.findByLabelText(/column says whether/);
    const options = within(select)
      .getAllByRole('option')
      .map((o) => o.value)
      .filter(Boolean);
    expect(options).toEqual(COLUMNS);
  });

  it('confirms every non-target, non-personal column by default and lets the user untick one', async () => {
    renderPage();
    await fillRequired();
    const boxes = within(featureGroup()).getAllByRole('checkbox');
    expect(boxes).toHaveLength(COLUMNS.length - 2);
    expect(boxes.every((b) => b.checked)).toBe(true);
    expect(within(featureGroup()).queryByRole('checkbox', { name: 'converted' })).toBeNull();
    expect(within(featureGroup()).queryByRole('checkbox', { name: 'notes' })).toBeNull();

    await userEvent.click(within(featureGroup()).getByRole('checkbox', { name: 'lead_id' }));
    await userEvent.click(screen.getByRole('button', { name: 'Save setup' }));

    const [id, body] = api.putConfig.mock.calls[0];
    expect(id).toBe(SESSION);
    expect(body.target_column).toBe('converted');
    expect(body.positive_label).toBeNull();
    expect(body.confirmed_features).not.toContain('lead_id');
    expect(body.confirmed_features).not.toContain('converted');
    expect(body.confirmed_features).not.toContain('notes');
    expect(body.confirmed_features).toHaveLength(COLUMNS.length - 3);
    expect(body.personal_data_columns).toEqual(['notes']);
    expect(await screen.findByRole('status')).toHaveTextContent('Setup saved');
    expect(screen.getByRole('link', { name: 'Check data quality' })).toHaveAttribute(
      'href',
      '/quality',
    );
  });

  it('marks detected personal data by default and lets the user correct it', async () => {
    renderPage();
    await fillRequired();
    const detected = within(personalGroup()).getByRole('checkbox', { name: 'notes' });
    expect(detected).toBeChecked();

    await userEvent.click(detected);
    expect(within(featureGroup()).getByRole('checkbox', { name: 'notes' })).toBeChecked();
    await userEvent.click(screen.getByRole('button', { name: 'Save setup' }));

    const body = api.putConfig.mock.calls[0][1];
    expect(body.personal_data_columns).toEqual([]);
    expect(body.confirmed_features).toContain('notes');
  });

  it('lets the user mark a missed column as personal data', async () => {
    renderPage();
    await fillRequired();
    await userEvent.selectOptions(screen.getByLabelText(/Mark another column/), 'lead_id');

    expect(within(personalGroup()).getByRole('checkbox', { name: /lead_id/ })).toBeChecked();
    expect(within(personalGroup()).getByText('(marked by you)')).toBeInTheDocument();
    expect(within(featureGroup()).queryByRole('checkbox', { name: 'lead_id' })).toBeNull();
    await userEvent.click(screen.getByRole('button', { name: 'Save setup' }));

    const body = api.putConfig.mock.calls[0][1];
    expect(body.personal_data_columns).toEqual(['notes', 'lead_id']);
    expect(body.confirmed_features).not.toContain('lead_id');
    expect(await screen.findByRole('status')).toHaveTextContent('marked as personal data');
  });

  it('still works when the personal-data check fails, and says so', async () => {
    api.getQuality.mockRejectedValueOnce(new ApiError('HTTP_ERROR', 'Server error.', 500));
    renderPage();
    await fillRequired();
    expect(screen.getByRole('alert')).toHaveTextContent('could not check for personal data');
    expect(within(personalGroup()).queryAllByRole('checkbox')).toHaveLength(0);
    expect(
      within(featureGroup())
        .getAllByRole('checkbox')
        .every((b) => b.checked),
    ).toBe(true);
  });

  it('sends the positive label and K', async () => {
    renderPage();
    await fillRequired();
    await userEvent.type(screen.getByLabelText(/means "converted"/), ' won ');
    await userEvent.selectOptions(screen.getByLabelText(/Main measure/), 'precision_at_k');
    expect(screen.getByLabelText(/How many leads/)).toBeRequired();
    await userEvent.type(screen.getByLabelText(/How many leads/), '30');
    await userEvent.click(screen.getByRole('button', { name: 'Save setup' }));
    const body = api.putConfig.mock.calls[0][1];
    expect(body.positive_label).toBe('won');
    expect(body.primary_metric).toBe('precision_at_k');
    expect(body.k).toBe(30);
  });

  it('shows the backend error message when saving fails', async () => {
    api.putConfig.mockRejectedValueOnce(
      new ApiError('VALIDATION_ERROR', 'target_column must contain two classes.', 422),
    );
    renderPage();
    await fillRequired();
    await userEvent.click(screen.getByRole('button', { name: 'Save setup' }));
    expect(await screen.findByText(/must contain two classes/)).toBeInTheDocument();
    expect(screen.queryByText('Setup saved')).toBeNull();
  });

  it('shows column names as plain text', async () => {
    const evil = structuredClone(mockSession);
    evil.inspection.column_info[0].name = '<img src=x onerror=alert(1)>';
    api.getSession.mockResolvedValue(evil);
    const { container } = renderPage();
    await userEvent.selectOptions(await screen.findByLabelText(/column says whether/), 'converted');
    expect(container.querySelector('img')).toBeNull();
    expect(screen.getByRole('checkbox', { name: '<img src=x onerror=alert(1)>' })).toBeTruthy();
  });

  it('fills the form from the saved setup and keeps settings it does not show', async () => {
    const config = {
      ...mockConfig,
      personal_data_columns: [],
      acknowledged_warnings: ['HIGH_CARDINALITY:lead_id'],
      group_column: 'lead_id',
      time_column: null,
    };
    api.getSession.mockResolvedValue({ ...structuredClone(mockSession), config });
    renderPage();
    expect(await screen.findByLabelText(/column says whether/)).toHaveValue('converted');
    expect(screen.getByLabelText(/means "converted"/)).toHaveValue('1');
    expect(screen.getByLabelText(/When will you use/)).toHaveValue(config.prediction_moment);
    expect(screen.getByLabelText(/How many leads/)).toHaveValue(30);
    expect(within(personalGroup()).getByRole('checkbox', { name: 'notes' })).not.toBeChecked();
    const ticked = within(featureGroup())
      .getAllByRole('checkbox')
      .filter((b) => b.checked);
    expect(ticked).toHaveLength(config.confirmed_features.length);

    await userEvent.click(screen.getByRole('button', { name: 'Save setup' }));
    const body = api.putConfig.mock.calls[0][1];
    const { session_id, updated_at } = config;
    expect({ ...body, session_id, updated_at }).toEqual(config);
  });

  it('asks for an upload when there is no session', () => {
    renderPage(null);
    expect(screen.getByText('No dataset yet')).toBeInTheDocument();
    expect(api.getSession).not.toHaveBeenCalled();
  });
});

describe('toConfigRequest', () => {
  it('drops the target from features and personal data, and blanks to null', () => {
    const body = toConfigRequest({
      target_column: 'y',
      positive_label: '  ',
      prediction_moment: 'now',
      confirmed_features: ['a', 'y'],
      personal_data_columns: ['email', 'y'],
      primary_metric: 'pr_auc',
      k: '',
    });
    expect(body).toEqual({
      target_column: 'y',
      positive_label: null,
      prediction_moment: 'now',
      confirmed_features: ['a'],
      personal_data_columns: ['email'],
      primary_metric: 'pr_auc',
      k: null,
    });
  });
});

describe('toConfigRequest with a saved setup', () => {
  const form = {
    target_column: 'y',
    positive_label: '',
    prediction_moment: 'now',
    confirmed_features: ['account'],
    personal_data_columns: [],
    primary_metric: 'pr_auc',
    k: '',
  };
  const saved = { target_column: 'y', group_column: 'account', acknowledged_warnings: ['a'] };

  it('drops a split column that is now a model input', () => {
    expect(toConfigRequest(form, saved).group_column).toBeNull();
  });

  it('keeps accepted warnings only for the same outcome and prediction moment', () => {
    const same = { ...saved, positive_label: '1', prediction_moment: 'now' };
    const accepted = (changes) =>
      toConfigRequest({ ...form, positive_label: '1', ...changes }, same).acknowledged_warnings;
    expect(accepted({})).toEqual(['a']);
    expect(accepted({ prediction_moment: 'later' })).toEqual([]);
    expect(accepted({ positive_label: '0' })).toEqual([]);
  });

  it('drops hidden settings when the outcome column changes', () => {
    const body = toConfigRequest(form, { ...saved, target_column: 'other' });
    expect(body).not.toHaveProperty('group_column');
    expect(body).not.toHaveProperty('acknowledged_warnings');
  });
});

describe('piiColumns', () => {
  it('returns only columns with a LIKELY_PII finding', () => {
    const report = {
      findings: [
        { code: 'LIKELY_PII', column: 'email' },
        { code: 'HIGH_CARDINALITY', column: 'lead_id' },
        { code: 'LIKELY_PII', column: null },
      ],
    };
    expect(piiColumns(report)).toEqual(['email']);
    expect(piiColumns(null)).toEqual([]);
  });
});
