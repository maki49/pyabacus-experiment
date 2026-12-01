// Direct ABACUS calls used by the same-process Python timing harness.
#include "native_grid.h"
#include "source_base/matrix.h"
#include "source_hamilt/module_gint/gint_dvlocal.h"
#include "source_hamilt/module_gint/gint_interface.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
struct Benchmark
{
    RadialCollection orbitals;
    std::unique_ptr<pyabacus::NativeGrid> grid;
    hamilt::HContainer<double> vl;
    hamilt::HContainer<double> dm;
    std::vector<hamilt::HContainer<double>*> dm_spin;
    std::vector<double> rho;
    std::vector<double> field;
    std::vector<const double*> fields;
    std::unique_ptr<ModuleGint::Gint_dvlocal> gradient;
    ModuleBase::matrix force;
};

// ctypes copies the error string on return. Keep C++ exceptions inside the library.
template <typename Function>
const char* checked(Function operation)
{
    static thread_local std::string message;
    try
    {
        operation();
        return nullptr;
    }
    catch (const std::exception& e)
    {
        message = e.what();
        return message.c_str();
    }
    catch (...)
    {
        return "Unknown direct C++ benchmark error";
    }
}
}

extern "C" const char* bench_create(Benchmark** result, const char* orbital, const double* lattice_data,
                                     const double* positions, int nat, int mesh_size, bool cuda,
                                     const double* field, const double* dm, std::size_t nnr, bool derivatives)
{
    return checked([&] {
        std::unique_ptr<Benchmark> b(new Benchmark);
        const std::string path = orbital;
        b->orbitals.build(1, &path, 'o');
        std::array<double, 9> lattice;
        std::copy_n(lattice_data, lattice.size(), lattice.begin());
        std::vector<ModuleGint::Vec3d> fraction;
        for (int i = 0; i < nat; ++i)
        {
            const double* site = positions + 3 * i;
            fraction.emplace_back(site[0], site[1], site[2]);
        }
        const std::vector<int> species(nat, 0);
        const std::array<int, 3> mesh = {{mesh_size, mesh_size, mesh_size}};
        b->grid.reset(new pyabacus::NativeGrid(lattice, fraction, species, b->orbitals, mesh, cuda));
        b->vl = b->grid->info().get_hr<double>();
        b->dm = b->grid->info().get_hr<double>();
        if (static_cast<std::size_t>(b->dm.get_nnr()) != nnr)
        {
            throw std::runtime_error("Direct C++ and Python packed layouts have different lengths");
        }
        std::copy_n(dm, nnr, b->dm.get_wrapper());
        b->dm_spin.push_back(&b->dm);
        const std::size_t ngrid = b->grid->info().get_local_mgrid_num();
        b->field.assign(field, field + ngrid);
        if (derivatives)
        {
            b->gradient.reset(new ModuleGint::Gint_dvlocal(b->grid->info(), b->field.data(), true));
            b->fields.push_back(b->field.data());
            b->force.create(nat, 3);
        }
        else
        {
            b->rho.resize(ngrid);
        }
        *result = b.release();
    });
}

extern "C" const char* bench_run(Benchmark* b, double* seconds)
{
    return checked([&] {
        using Clock = std::chrono::steady_clock;
        const auto& info = b->grid->info();
        double* rho_data = b->rho.data();
        const auto start = Clock::now();
        b->vl.set_zero();
        ModuleGint::cal_gint_vl(info, b->field.data(), &b->vl);
        const auto middle = Clock::now();
        std::fill(b->rho.begin(), b->rho.end(), 0.);
        ModuleGint::cal_gint_rho(info, b->dm_spin, 1, &rho_data, false);
        const auto end = Clock::now();
        seconds[0] = std::chrono::duration<double>(middle - start).count();
        seconds[1] = std::chrono::duration<double>(end - middle).count();
    });
}

extern "C" const char* bench_run_derivatives(Benchmark* b, double* seconds)
{
    return checked([&] {
        using Clock = std::chrono::steady_clock;
        const auto& info = b->grid->info();
        const auto start = Clock::now();
        b->gradient->cal_dvlocal();  // owns the three directed HContainers
        const auto middle = Clock::now();
        b->force.zero_out();
        ModuleGint::cal_gint_fvl(info, 1, b->fields, b->dm_spin, true, false, &b->force, nullptr);
        const auto end = Clock::now();
        seconds[0] = std::chrono::duration<double>(middle - start).count();
        seconds[1] = std::chrono::duration<double>(end - middle).count();
    });
}

// Copy host outputs only for validation, outside the timed operations.
extern "C" void bench_copy(Benchmark* b, double* vl, double* rho)
{
    std::copy_n(b->vl.get_wrapper(), b->vl.get_nnr(), vl);
    std::copy(b->rho.begin(), b->rho.end(), rho);
}

extern "C" void bench_copy_derivatives(Benchmark* b, double* dvlocal, double* fvl)
{
    const std::size_t size = b->dm.get_nnr();
    std::copy_n(b->gradient->get_pvdpRx()->get_wrapper(), size, dvlocal);
    std::copy_n(b->gradient->get_pvdpRy()->get_wrapper(), size, dvlocal + size);
    std::copy_n(b->gradient->get_pvdpRz()->get_wrapper(), size, dvlocal + 2 * size);
    std::copy_n(b->force.c, static_cast<std::size_t>(b->force.nr) * 3, fvl);
}

extern "C" void bench_destroy(Benchmark* b)
{
    delete b;
}
