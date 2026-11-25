import { useCallback, useEffect, useState } from 'react';

/**
 * Run an API call and track {data, error, loading}. Pass `null` as fn to skip the call.
 * @param {(() => Promise<any>) | null} fn
 * @param {any[]} deps re-run when these change
 */
export function useApi(fn, deps) {
  const [state, setState] = useState({ data: null, error: null, loading: Boolean(fn) });
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!fn) {
      setState({ data: null, error: null, loading: false });
      return undefined;
    }
    let cancelled = false;
    setState((s) => ({ ...s, loading: true, error: null }));
    fn().then(
      (data) => !cancelled && setState({ data, error: null, loading: false }),
      (error) => !cancelled && setState({ data: null, error, loading: false }),
    );
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { ...state, reload };
}
