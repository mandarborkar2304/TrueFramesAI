import { useEffect, useState } from 'react';
import { fetchHealth } from '../api/client';
import type { HealthStatus } from '../types/analysis';

export function useHealth() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((status) => {
        if (active) {
          setHealth(status);
          setHealthError(false);
        }
      })
      .catch(() => {
        if (active) setHealthError(true);
      });
    return () => {
      active = false;
    };
  }, []);

  return { health, healthError };
}
