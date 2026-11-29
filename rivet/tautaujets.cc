// tautaujets: Rivet analysis writing particle-level jets to a CSV file for the PAIRS inference code.
//
// Usage (via rivet/runPythiaRivet.sh, which writes the Pythia card):
//   Rivet:analyses = {tautaujets:csvname=<name>.csv:weighted=<true|false>:nominalkl=<kl>:weightscale=<x>}
// Options: csvname (required); weighted (true for MadGraph-reweighted HH samples: one weight column
//   per kappa_lambda point); nominalkl (kappa_lambda of the sample, default 1; names the nominal weight
//   column); weightscale (default 1.0, multiplies every weight column).
// Jets: anti-kT R = 0.4 on visible final-state particles (|eta| < 5) after vetoing dressed prompt
//   e/mu (pT > 25 GeV, |eta| < 2.5); kept if pT > 20 GeV and |eta| < 2.5, flagged btagged / ctagged /
//   tautagged (tau-tag only if not b-tagged).
// Preselection: events with < 4 jets, < 2 b-tagged or < 2 tau-tagged jets write no rows (but are
//   still counted in n_gen).
// Output: <csvname> with one row per jet: eventnumber,btagged,ctagged,tautagged,px,py,pz,<weight cols>
//   (unweighted samples: weight_nom; weighted: weight_kl<nominalkl>, then weight_<name> for every
//   other HepMC weight whose name starts with "kl"); and <csvname>.meta containing n_gen=<events processed>.
// -*- C++ -*-
#include "Rivet/Analysis.hh"
#include "Rivet/AnalysisHandler.hh"
#include "Rivet/Projections/FinalState.hh"
#include "Rivet/Projections/PromptFinalState.hh"
#include "Rivet/Projections/VetoedFinalState.hh"
#include "Rivet/Projections/VisibleFinalState.hh"
#include "Rivet/Projections/IdentifiedFinalState.hh"
#include "Rivet/Projections/LeptonFinder.hh"
#include "Rivet/Projections/FastJets.hh"


namespace Rivet {


  /// @brief Add a short analysis description here
  class tautaujets : public Analysis {
  public:

    /// Constructor
    RIVET_DEFAULT_ANALYSIS_CTOR(tautaujets);


    /// @name Analysis methods
    /// @{

    /// Book histograms and initialise projections before the run
    void init() {

      // Initialise and register projections

      // handler().skipMultiWeights(true);

      // The basic final-state projection:
      // all final-state particles within
      // the given eta acceptance
      const VisibleFinalState vfs(Cuts::abseta < 5);

      PromptFinalState prompt(vfs);
      prompt.acceptTauDecays(true);

      IdentifiedFinalState photons(prompt);
      photons.acceptIdPair(PID::PHOTON);

      IdentifiedFinalState electrons(prompt);
      electrons.acceptIdPair(PID::ELECTRON);

      IdentifiedFinalState muons(prompt);
      muons.acceptIdPair(PID::MUON);

      Cut leptoncuts = Cuts::abseta < 2.5 && Cuts::pT > 25*GeV;

      LeptonFinder dressedelectrons(electrons, photons, 0.1, leptoncuts);
      declare(dressedelectrons, "dressedelectrons");

      LeptonFinder dressedmuons(muons, photons, 0.1, leptoncuts);
      declare(dressedmuons, "dressedmuons");

      VetoedFinalState jetfs(vfs);
      jetfs.addVetoOnThisFinalState(dressedelectrons);
      jetfs.addVetoOnThisFinalState(dressedmuons);


      FastJets jets
        ( jetfs
        , JetAlg::ANTIKT
        , 0.4
        , JetMuons::NONE, JetInvisibles::NONE
        );

      declare(jets, "jets");


      csv = ofstream();
      csvname = getOption("csvname");
      weighted = getOption("weighted") == "true";
      weightscale = getOption<double>("weightscale", 1.0);
      cout << "writing to csv file " << csvname << " (weightscale=" << weightscale << ")" << endl;

      csv.open(csvname);

      // Nominal (index-0) kappa_lambda of the sample, used to name the nominal
      // weight column of weighted (reweighted HH) samples, e.g. weight_kl1.
      nominalkl = getOption("nominalkl", "1");

      eventnumber = 0;

      // The header is written on the first event, once the HepMC weight names
      // are known (see writeHeader).
      headerwritten = false;

      return;
    }


    /// Perform the per-event analysis
    void analyze(const Event& event) {

      if (!headerwritten) writeHeader(event.genEvent());

      // Retrieve dressed leptons, sorted by pT
      const Jets& jets = 
        apply<FastJets>(event, "jets")
          .jetsByPt(Cuts::abseta < 2.5 && Cuts::pT > 20*GeV);

      vector<bool> btags, ctags, tautags;
      int n_b = 0, n_tau = 0;

      for (const auto& j : jets) {
        bool btag = j.bTagged();
        bool ctag = j.cTagged();
        bool tautag = !btag && j.tauTagged();

        if (btag) n_b++;
        if (tautag) n_tau++;

        btags.push_back(btag);
        ctags.push_back(ctag);
        tautags.push_back(tautag);
      }

      if (jets.size() < 4 || n_b < 2 || n_tau < 2) {
        eventnumber++;
        return;
      }

      const GenEvent* genevent = event.genEvent();
      const std::valarray<double>& wgts = HepMCUtils::weights(*genevent);

      for (int i = 0; i < jets.size(); i++) {
        const Jet& j = jets.at(i);
        bool btag = btags.at(i);
        bool ctag = ctags.at(i);
        bool tautag = tautags.at(i);
        double wnom = wgts[0] * weightscale;

        csv
          << eventnumber
          << ","
          << int(btag)
          << ","
          << int(ctag)
          << ","
          << int(tautag)
          << ","
          << j.px()
          << ","
          << j.py()
          << ","
          << j.pz()
          << ","
          << wnom;

        // Reweighted columns, in the order announced in the header.
        for (size_t iw : rwindices)
          csv << "," << wgts[iw] * weightscale;

        csv << endl;

      }

      // it's alright to only increment event number after the veto.
      eventnumber++;

      return;
    }


    /// Normalise histograms etc., after the run
    void finalize() {
      if (!headerwritten) writeHeader(nullptr);
      csv.close();
      ofstream meta(csvname + ".meta");
      meta << "n_gen=" << eventnumber << endl;
      meta.close();
    }


    /// @}

    private:

      /// Write the CSV header. For weighted samples the weight columns are
      /// named from the HepMC weight names, so downstream code can select them
      /// by name rather than by position:
      ///   weight_kl<nominalkl>   nominal weight (HepMC index 0)
      ///   weight_<name>          every other weight whose name starts with "kl"
      ///                          (MadGraph reweighting names, e.g. kl0, kl2, kl10)
      /// Unweighted samples get a single weight_nom column.
      void writeHeader(const GenEvent* genevent) {
        csv << "eventnumber,btagged,ctagged,tautagged,px,py,pz";

        rwindices.clear();
        if (!weighted) {
          csv << ",weight_nom";
        } else {
          csv << ",weight_kl" << nominalkl;
          if (genevent) {
            const vector<string> names = HepMCUtils::weightNames(*genevent);
            for (size_t i = 1; i < names.size(); i++) {
              if (names[i].rfind("kl", 0) == 0) {
                rwindices.push_back(i);
                csv << ",weight_" << names[i];
              }
            }
          }
          if (rwindices.size() < 2)
            cout
              << "WARNING: fewer than two 'kl*' reweighting weights found; "
              << "kappa_lambda reweighting needs at least three kl points in total."
              << endl;
        }

        csv << endl;
        headerwritten = true;
      }

      bool weighted;
      bool headerwritten;
      string nominalkl;
      vector<size_t> rwindices;
      double weightscale;
      string csvname;
      ofstream csv;
      int eventnumber;

  };


  RIVET_DECLARE_PLUGIN(tautaujets);

}
