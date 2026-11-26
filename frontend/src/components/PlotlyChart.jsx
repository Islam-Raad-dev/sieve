import { lazy, Suspense } from 'react';
import PropTypes from 'prop-types';
import { LoadingState } from './StateViews.jsx';

// Plotly is large: load it only when a chart is shown. Figures come from the backend.
const Plot = lazy(async () => {
  const [{ default: Plotly }, { default: factory }] = await Promise.all([
    import('plotly.js-dist-min'),
    import('react-plotly.js/factory'),
  ]);
  return { default: factory(Plotly) };
});

/** Renders a Plotly figure JSON ({data, layout}) produced by the backend. */
export function PlotlyChart({ figure, title }) {
  return (
    <Suspense fallback={<LoadingState label="Loading chart…" />}>
      <Plot
        data={figure.data || []}
        layout={{ autosize: true, title: { text: title }, ...(figure.layout || {}) }}
        style={{ width: '100%', minHeight: 320 }}
        config={{ displaylogo: false, responsive: true }}
        useResizeHandler
      />
    </Suspense>
  );
}

PlotlyChart.propTypes = {
  figure: PropTypes.shape({ data: PropTypes.array, layout: PropTypes.object }).isRequired,
  title: PropTypes.string,
};
