import { Route, Routes } from 'react-router';
import Layout from './Layout.jsx';
import DashboardPage from '../pages/Dashboard/DashboardPage.jsx';
import UploadPage from '../pages/Upload/UploadPage.jsx';
import SetupPage from '../pages/Setup/SetupPage.jsx';
import QualityPage from '../pages/Quality/QualityPage.jsx';
import EdaPage from '../pages/Eda/EdaPage.jsx';
import ModelsPage from '../pages/Models/ModelsPage.jsx';
import ExplainPage from '../pages/Explain/ExplainPage.jsx';
import ScorePage from '../pages/Score/ScorePage.jsx';
import ExportPage from '../pages/Export/ExportPage.jsx';
import { EmptyState } from '../components/StateViews.jsx';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<DashboardPage />} />
        <Route path="upload" element={<UploadPage />} />
        <Route path="setup" element={<SetupPage />} />
        <Route path="quality" element={<QualityPage />} />
        <Route path="explore" element={<EdaPage />} />
        <Route path="models" element={<ModelsPage />} />
        <Route path="explain" element={<ExplainPage />} />
        <Route path="score" element={<ScorePage />} />
        <Route path="export" element={<ExportPage />} />
        <Route path="*" element={<EmptyState title="Page not found." />} />
      </Route>
    </Routes>
  );
}
