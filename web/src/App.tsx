import { BrowserRouter, Route, Routes, useParams } from 'react-router-dom';
import { Layout } from './components/Layout';
import { CalibrationPage } from './pages/CalibrationPage';
import { ComparePage } from './pages/ComparePage';
import { NotFoundPage } from './pages/NotFoundPage';
import { PartPage } from './pages/PartPage';
import { PartsPage } from './pages/PartsPage';
import { ScanProgressPage, ScanStartPage } from './pages/ScanPages';
import { ScanResultPage } from './pages/ScanResultPage';

// Entity pages are keyed by their id: switching to another part or scan mounts a fresh page
// (skeleton of the same size) instead of showing the previous entity's data.
function PartRoute() {
  const { partId = '' } = useParams();
  return <PartPage key={partId} partId={partId} />;
}

function CompareRoute() {
  const { partId = '' } = useParams();
  return <ComparePage key={partId} partId={partId} />;
}

function ScanStartRoute() {
  const { partId = '' } = useParams();
  return <ScanStartPage key={partId} partId={partId} />;
}

function ScanProgressRoute() {
  const { partId = '', jobId = '' } = useParams();
  return <ScanProgressPage key={jobId} partId={partId} jobId={jobId} />;
}

function ScanResultRoute() {
  const { scanId = '' } = useParams();
  return <ScanResultPage key={scanId} scanId={scanId} />;
}

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<PartsPage />} />
          <Route path="parts/:partId" element={<PartRoute />} />
          <Route path="parts/:partId/compare" element={<CompareRoute />} />
          <Route path="parts/:partId/scan" element={<ScanStartRoute />} />
          <Route path="parts/:partId/scan/:jobId" element={<ScanProgressRoute />} />
          <Route path="scans/:scanId" element={<ScanResultRoute />} />
          <Route path="calibration" element={<CalibrationPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
