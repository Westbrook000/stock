import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { WorkbenchLayout } from './components/WorkbenchLayout';
import { AlertPoolPage } from './pages/AlertPoolPage';
import { DailyBacktestPage } from './pages/DailyBacktestPage';
import { DetailPage } from './pages/DetailPage';
import { ScanPage } from './pages/ScanPage';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      refetchOnWindowFocus: false,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<WorkbenchLayout />}>
            <Route path="/" element={<Navigate to="/scan" replace />} />
            <Route path="/scan" element={<ScanPage />} />
            <Route path="/detail" element={<DetailPage />} />
            <Route path="/alert-pool" element={<AlertPoolPage />} />
            <Route path="/daily-backtest" element={<DailyBacktestPage />} />
            <Route path="*" element={<Navigate to="/scan" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
