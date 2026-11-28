import gaspype as gp
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from torch.func import grad, jacfwd, jacrev, vmap  # noqa: E402

species = 'CH4, H2O, H2, CO2, CO, O2, N2'
fs = gp.fluid_system(species)
fs_torch = gp.fluid_system(species, backend='torch')
composition = np.array([[1, 2, 0, 0, 0, 0, 0.5], [0.5, 1, 0.2, 0, 0.1, 0, 0]])
t = np.array([900.0, 1300.0])
p = 2e5


def is_same(result, reference):
    """Check that result is a float64 tensor with the values of the NumPy reference"""
    assert isinstance(result, torch.Tensor), f'{type(result)} is not a tensor'
    assert result.dtype == torch.float64
    return result.detach().numpy() == pytest.approx(reference, rel=1e-9, abs=1e-30)


def test_backend_selection():
    for backend in ['torch', 'pytorch', torch]:
        fs_backend = gp.fluid_system('H2, H2O, O2', backend=backend)
        assert fs_backend.np is torch
        assert is_same(fs_backend.array_molar_mass, gp.fluid_system('H2, H2O, O2').array_molar_mass)
        assert is_same(fs_backend.get_species_h(900), gp.fluid_system('H2, H2O, O2').get_species_h(900))

    # Fluid systems derived from a fluid system keep its backend
    assert (fs_torch + gp.fluid_system('Ar', backend='torch')).np is torch


def test_device():
    for device in ['cpu', torch.device('cpu')]:
        fs_cpu = gp.fluid_system(species, backend='torch', device=device)
        assert fs_cpu.device == torch.device('cpu')
        assert fs_cpu.array_molar_mass.device == torch.device('cpu')

    fl = gp.fluid(composition, fs_cpu)
    assert fl.array_composition.device == torch.device('cpu')
    assert gp.equilibrium(fl, t, p).array_composition.device == torch.device('cpu')

    with pytest.raises(ValueError):
        gp.fluid_system('H2, H2O, O2', device='cpu')

    if torch.cuda.is_available():
        fs_gpu = gp.fluid_system(species, backend='torch', device='gpu')
        assert fs_gpu.device == torch.device('cuda')
        fl = gp.fluid(composition, fs_gpu)
        assert is_same(gp.equilibrium(fl, t, p).array_composition.cpu(),
                       gp.equilibrium(gp.fluid(composition, fs), t, p).array_composition)


def test_fluid_properties():
    ref = gp.fluid(composition, fs)

    # The backend of the fluid system determines the type of the results,
    # independent of the type of the arguments
    for comp, temp in [(composition, t), (torch.asarray(composition), torch.asarray(t)),
                       (composition.tolist(), t.tolist()), (composition, torch.asarray(t, dtype=torch.float32))]:
        fl = gp.fluid(comp, fs_torch)

        assert is_same(fl.array_composition, ref.array_composition)
        assert is_same(fl.array_fractions, ref.array_fractions)
        assert is_same(fl.array_elemental_composition, ref.array_elemental_composition)
        assert is_same(fl.total, ref.total)
        assert is_same(fl.get_h(temp), ref.get_h(t))
        assert is_same(fl.get_H(temp), ref.get_H(t))
        assert is_same(fl.get_s(temp, p), ref.get_s(t, p))
        assert is_same(fl.get_S(temp, p), ref.get_S(t, p))
        assert is_same(fl.get_cp(temp), ref.get_cp(t))
        assert is_same(fl.get_g(temp, p), ref.get_g(t, p))
        assert is_same(fl.get_G(temp, p), ref.get_G(t, p))
        assert is_same(fl.get_g_rt(temp, p), ref.get_g_rt(t, p))
        assert is_same(fl.get_v(temp, p), ref.get_v(t, p))
        assert is_same(fl.get_vm(temp, p), ref.get_vm(t, p))
        assert is_same(fl.get_mass(), ref.get_mass())
        assert is_same(fl.get_molar_mass(), ref.get_molar_mass())
        assert is_same(fl.get_density(temp, p), ref.get_density(t, p))
        assert is_same(fl.get_x('H2O'), ref.get_x('H2O'))
        assert is_same(fl.get_n(['N2', 'CH4']), ref.get_n(['N2', 'CH4']))

    # Python scalars are converted to float64 instead of the default dtype of PyTorch
    fl = gp.fluid({'H2': 1, 'H2O': 2}, fs_torch, shape=(3,))
    assert is_same(fl.get_h(900.3), gp.fluid({'H2': 1, 'H2O': 2}, fs, shape=(3,)).get_h(900.3))
    assert 'H2O' in repr(fl[0])


def test_fluid_operations():
    ref = gp.fluid(composition, fs)
    fl = gp.fluid(composition, fs_torch)

    assert is_same((fl * 2).array_composition, (ref * 2).array_composition)
    assert is_same((2 * fl).array_composition, (ref * 2).array_composition)
    assert is_same((fl * t).array_composition, (ref * t).array_composition)
    assert is_same((fl * torch.asarray(t)).array_composition, (ref * t).array_composition)
    assert is_same((fl / t).array_composition, (ref / t).array_composition)
    assert is_same((-fl).array_composition, (-ref).array_composition)
    assert is_same((fl + fl).array_composition, (ref + ref).array_composition)
    assert is_same((fl - fl[0]).array_composition, (ref - ref[0]).array_composition)
    assert is_same(gp.stack([fl, fl]).array_composition, gp.stack([ref, ref]).array_composition)
    assert is_same(gp.concat([fl, fl]).array_composition, gp.concat([ref, ref]).array_composition)

    # Fluid systems with a subset of the species and with additional species
    sub_ref = gp.fluid({'N2': 0.3, 'H2': 1.0}, gp.fluid_system('N2, H2'))
    sub = gp.fluid({'N2': 0.3, 'H2': 1.0}, gp.fluid_system('N2, H2', backend='torch'))
    assert is_same((fl - sub).array_composition, (ref - sub_ref).array_composition)
    assert is_same((sub + fl).array_composition, (ref + sub_ref).array_composition)

    other_ref = gp.fluid({'H2': 1.0, 'Ar': 0.3})
    other = gp.fluid({'H2': 1.0, 'Ar': 0.3}, gp.fluid_system('H2, Ar', backend='torch'))
    assert (fl + other).fs.np is torch
    assert is_same((fl + other).array_composition, (ref + other_ref).array_composition)
    assert is_same((gp.elements(fl) + other).array_elemental_composition,
                   (gp.elements(ref) + other_ref).array_elemental_composition)


def test_elements():
    ref_fl = gp.fluid(composition, fs)
    ref = gp.elements(ref_fl)
    fl = gp.fluid(composition, fs_torch)
    el = gp.elements(fl)

    assert is_same(el.array_elemental_composition, ref.array_elemental_composition)
    assert is_same(el.get_mass(), ref.get_mass())
    assert is_same(gp.elements({'H': 2, 'O': 1}, fs_torch, shape=(3,)).get_mass(),
                   gp.elements({'H': 2, 'O': 1}, fs, shape=(3,)).get_mass())
    assert is_same((el * t).array_elemental_composition, (ref * t).array_elemental_composition)
    assert is_same((el + fl).array_elemental_composition, (ref + ref_fl).array_elemental_composition)
    assert np.asarray(el) == pytest.approx(np.asarray(ref))

    # Conversion to NumPy of tensors with gradient tracking
    k = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    assert np.asarray(el * k) == pytest.approx(np.asarray(ref) * 2)


def test_equilibrium():
    ref = gp.fluid(composition, fs)
    fl = gp.fluid(composition, fs_torch)

    assert is_same(gp.equilibrium(fl, t, p).array_composition,
                   gp.equilibrium(ref, t, p).array_composition)
    assert is_same(gp.equilibrium(fl, torch.asarray(t), p).array_composition,
                   gp.equilibrium(ref, t, p).array_composition)
    assert is_same(gp.equilibrium(fl, 1000).array_composition,
                   gp.equilibrium(ref, 1000).array_composition)
    assert is_same(gp.equilibrium(gp.elements(fl), t, p).array_composition,
                   gp.equilibrium(gp.elements(ref), t, p).array_composition)

    # No reactions
    el_composition = np.array([[2.0, 1.0, 0.5], [1.0, 0.0, 3.0]])
    assert is_same(gp.equilibrium(gp.elements(el_composition, gp.fluid_system('H2, N2, Ar', backend='torch')), 1000).array_composition,
                   gp.equilibrium(gp.elements(el_composition, gp.fluid_system('H2, N2, Ar')), 1000).array_composition)


def test_equilibrium_hp():
    ref = gp.fluid(composition, fs)
    fl = gp.fluid(composition, fs_torch)
    h = ref.get_H(t)

    for f, f_ref in [(fl, ref), (gp.elements(fl), gp.elements(ref))]:
        fl_out, t_out = gp.equilibrium_hp(f, h, p)
        ref_out, t_ref = gp.equilibrium_hp(f_ref, h, p)
        assert isinstance(t_out, torch.Tensor)
        assert t_out.numpy() == pytest.approx(t_ref, rel=1e-9)
        assert fl_out.array_composition.numpy() == pytest.approx(ref_out.array_composition, rel=1e-7, abs=1e-20)

    el = gp.elements(np.array([[2.0, 1.0, 0.5], [1.0, 0.0, 3.0]]), gp.fluid_system('H2, N2, Ar', backend='torch'))
    assert gp.equilibrium_hp(el, 0.0)[1].numpy() == pytest.approx(298.15, rel=1e-6)


def test_activity():
    ref = gp.fluid(composition, fs)
    fl = gp.fluid(composition, fs_torch)

    assert is_same(gp.activity(fl, t, p, 'C(gr)'), gp.activity(ref, t, p, 'C(gr)'))
    assert is_same(gp.carbon_activity(fl, t, p), gp.carbon_activity(ref, t, p))
    assert is_same(gp.oxygen_partial_pressure(fl, t, p), gp.oxygen_partial_pressure(ref, t, p))

    carbon = gp.species_system('C(gr)', backend='torch')
    assert is_same(gp.activity(fl, t, p, carbon), gp.activity(ref, t, p, gp.species_system('C(gr)')))


def x_h2_ref(t, p, x_h2o):
    fl = gp.fluid({'CH4': 1, 'N2': 0.3}, fs) + x_h2o * gp.fluid({'H2O': 1}, fs)
    return float(gp.equilibrium(fl, t, p).get_x('H2'))


def x_h2(t, p, x_h2o):
    fl = gp.fluid({'CH4': 1, 'N2': 0.3}, fs_torch) + x_h2o * gp.fluid({'H2O': 1}, fs_torch)
    return gp.equilibrium(fl, t, p).get_x('H2')


args, steps = (1000.3, 2e5, 2.0), (1e-2, 1.0, 1e-5)
finite_differences = [(x_h2_ref(*args[:i], a + d, *args[i + 1:]) - x_h2_ref(*args[:i], a - d, *args[i + 1:])) / (2 * d)
                      for i, (a, d) in enumerate(zip(args, steps))]


def test_autograd_equilibrium():
    # Gradients with respect to temperature, pressure and composition by implicit differentiation
    inputs = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in args]
    x_h2(*inputs).backward()
    assert [float(i.grad) for i in inputs] == pytest.approx(finite_differences, rel=1e-6)

    # Derivative of the enthalpy is the heat capacity
    t_in = torch.asarray(t, dtype=torch.float64).requires_grad_()
    fl = gp.fluid(composition[0], fs_torch)
    fl.get_h(t_in).sum().backward()
    assert t_in.grad.numpy() == pytest.approx(gp.fluid(composition[0], fs).get_cp(t), rel=1e-3)


def test_autograd_equilibrium_hp():
    ref = gp.fluid(composition[0], fs)
    fl = gp.fluid(composition[0], fs_torch)

    # Derivative of the adiabatic temperature by the inlet temperature
    fd = (gp.equilibrium_hp(ref, ref.get_H(900.01), p)[1] - gp.equilibrium_hp(ref, ref.get_H(899.99), p)[1]) / 0.02
    t_in = torch.tensor(900.0, dtype=torch.float64, requires_grad=True)
    gp.equilibrium_hp(fl, fl.get_H(t_in), p)[1].backward()
    assert float(t_in.grad) == pytest.approx(float(fd), rel=1e-6)

    # Without reactions the temperature follows from the enthalpy only
    el = gp.elements(np.array([2.0, 1.0, 0.5]), gp.fluid_system('H2, N2, Ar', backend='torch'))
    fl_el = gp.equilibrium(el, 700.0)
    h = fl_el.get_H(700.0).detach().requires_grad_()
    gp.equilibrium_hp(el, h)[1].backward()
    assert float(h.grad) == pytest.approx(1 / float(fl_el.get_cp(700.0) * fl_el.total), rel=1e-6)


def test_torch_func_transforms():
    t_vec = torch.linspace(900.0, 1300.0, 4, dtype=torch.float64)
    reference = [x_h2_ref(float(ti), p, 2.0) for ti in t_vec]

    # Iterations under vmap run with a fixed number of steps
    assert vmap(lambda ti: x_h2(ti, p, 2.0))(t_vec).numpy() == pytest.approx(reference, rel=1e-9)

    t0 = torch.tensor(args[0], dtype=torch.float64)
    for transform in [grad, jacfwd, jacrev]:
        assert float(transform(x_h2)(t0, *args[1:])) == pytest.approx(finite_differences[0], rel=1e-6)

    # Vectorized gradient
    gradients = vmap(grad(x_h2), in_dims=(0, None, None))(t_vec, p, 2.0)
    for g, ti in zip(gradients, t_vec):
        fd = (x_h2_ref(float(ti) + 1e-2, p, 2.0) - x_h2_ref(float(ti) - 1e-2, p, 2.0)) / 2e-2
        assert float(g) == pytest.approx(fd, rel=1e-6)

    # Jacobian of the equilibrium composition
    fl = gp.fluid(composition[0], fs_torch)
    jacobian = jacrev(lambda ti: gp.equilibrium(fl, ti, p).array_composition)(t0)
    ref = gp.fluid(composition[0], fs)
    fd = (gp.equilibrium(ref, args[0] + 1e-3, p).array_composition -
          gp.equilibrium(ref, args[0] - 1e-3, p).array_composition) / 2e-3
    assert jacobian.numpy() == pytest.approx(fd, rel=1e-6, abs=1e-12)

    # Second derivatives are available due to the cubic interpolation
    d2h = grad(grad(lambda ti: fs_torch.get_species_h(ti)[0]))(torch.tensor(1200.3, dtype=torch.float64))
    dcp = (fs.get_species_cp(1200.31) - fs.get_species_cp(1200.29))[0] / 0.02
    assert float(d2h) == pytest.approx(dcp, rel=1e-3)


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_torch_compile():
    # fullgraph=True fails on any graph break, e.g. by data-dependent control
    # flow, therefore the iterations must run with a fixed number of steps
    torch._dynamo.reset()
    compiled = torch.compile(x_h2, backend='aot_eager', fullgraph=True)
    t_vec = torch.linspace(900.0, 1300.0, 3, dtype=torch.float64)
    assert compiled(t_vec, p, 2.0).numpy() == pytest.approx([x_h2_ref(float(ti), p, 2.0) for ti in t_vec], rel=1e-9)

    t0 = torch.tensor(args[0], dtype=torch.float64, requires_grad=True)
    compiled(t0, p, 2.0).backward()
    assert float(t0.grad) == pytest.approx(finite_differences[0], rel=1e-6)

    fl = gp.fluid(composition, fs_torch)
    compiled_hp = torch.compile(lambda h: gp.equilibrium_hp(fl, h, p)[1], backend='aot_eager', fullgraph=True)
    ref = gp.fluid(composition, fs)
    assert compiled_hp(torch.asarray(ref.get_H(t))).numpy() == pytest.approx(
        gp.equilibrium_hp(ref, ref.get_H(t), p)[1], rel=1e-9)
