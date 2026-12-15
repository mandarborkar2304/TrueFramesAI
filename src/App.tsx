import { useState } from 'react';
import { AuthModal } from './components/auth/AuthModal';
import { DetectorWorkspace } from './components/detector/DetectorWorkspace';
import { Footer } from './components/layout/Footer';
import { Header } from './components/layout/Header';
import { AboutPage } from './components/pages/AboutPage';
import { HomePage } from './components/pages/HomePage';
import { useAuth } from './hooks/useAuth';
import { useHealth } from './hooks/useHealth';
import type { Page } from './types/analysis';

function App() {
  const [currentPage, setCurrentPage] = useState<Page>('home');
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const { user, setUser, logout } = useAuth();
  const { health, healthError } = useHealth();

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 bg-grid-slate text-slate-100">
      <Header
        user={user}
        health={health}
        healthError={healthError}
        currentPage={currentPage}
        setCurrentPage={setCurrentPage}
        onOpenAuth={() => setAuthModalOpen(true)}
        onLogout={() => void logout()}
      />

      <main className="flex-1">
        {currentPage === 'home' && <HomePage onNavigate={setCurrentPage} health={health} />}
        {currentPage === 'detect' && (
          <DetectorWorkspace
            user={user}
            health={health}
            onOpenAuth={() => setAuthModalOpen(true)}
          />
        )}
        {currentPage === 'about' && <AboutPage />}
      </main>

      <Footer />

      <AuthModal
        isOpen={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        onAuthenticated={(loggedInUser) => setUser(loggedInUser)}
      />
    </div>
  );
}

export default App;
