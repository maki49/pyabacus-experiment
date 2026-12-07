#ifndef SI_MULTIK_PROBE_H
#define SI_MULTIK_PROBE_H
#include "source_base/global_variable.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_basis/module_ao/parallel_orbitals.h"
#include "source_hamilt/module_hcontainer/hcontainer.h"
#include <fstream>
#include <iomanip>

// Reference capture at the complex LR operator's real/imaginary Gint return.
inline void dump_silicon_trial(const Parallel_Orbitals& pv, hamilt::HContainer<double>& hr,
                               const ModulePW::PW_Basis& pw, const double* rho, const double* v,
                               char part, int rank)
{
    const auto suffix = std::string(1, part) + "-" + std::to_string(rank) + ".txt";
    std::ofstream field("native-field-"+suffix);
    field << pw.nx << " " << pw.ny << " " << pw.nz << " " << pw.startz_current << " " << pw.nplane << "\n"
          << std::setprecision(17);
    for (int i=0; i<pw.nrxx; ++i) field << rho[i] << " " << v[i] << "\n";
    std::ofstream blocks("native-hR-"+suffix);
    const auto& layout = pv.para_2d();
    blocks << layout.nrproc() << " " << layout.ncproc() << " " << layout.irproc() << " "
           << layout.icproc() << " " << layout.nb() << "\n" << std::setprecision(17);
    for (int p=0; p<hr.size_atom_pairs(); ++p) {
        auto& block = hr.get_atom_pair(p);
        const int i = block.get_atom_i();
        const int j = block.get_atom_j();
        const auto rows = pv.get_indexes_row(i);
        const auto cols = pv.get_indexes_col(j);
        for (size_t t=0; t<block.get_R_size(); ++t) {
            const auto r = block.get_R_index(t);
            const auto* h = block.get_pointer(t);
            for (size_t u=0; u<rows.size(); ++u)
                for (size_t w=0; w<cols.size(); ++w)
                    blocks << i << " " << j << " " << r.x << " " << r.y << " " << r.z << " "
                           << rows[u] << " " << cols[w] << " " << h[u*cols.size()+w] << "\n";
        }
    }
}
#endif
