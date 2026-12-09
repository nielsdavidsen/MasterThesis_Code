import argparse
import time 
import os
import sys

# Example usage: 
# python run_sim_server.py Project/anti_square_slow_server.py --param ANTIBIOTIC=5 --param ANTIBIOTIC_DIFF=2000 --param S_R=10 --max-cells 100000 --max-time 600 --pickle-steps 100 --dt 0.05 --name my_simulation

# Home folder on every OS (expanduser gives C:\Users\<name> on Windows, /home/<name> on Linux)
DEFAULT_OUT_ROOT = '~/cellmodeller'

def parse_args():
    '''
    Parse command line arguments for running a CellModeller model headlessly (without a GUI)on a server.
    '''

    parser = argparse.ArgumentParser(description='CellModeller headless run for server simulations')
    parser.add_argument("model", nargs='?', 
                        help="Path to model file fx. Project/anti_square_slow_server.py")
    parser.add_argument("--param", action='append', default=[], metavar='NAME=VALUE',
                        help="Model specific parameter passed to the model as an env var, can be repeated "
                             "fx. --param ANTIBIOTIC=5 --param ANTIBIOTIC_DIFF=2000 --param S_R=10 "
                             "(defaults are set at the top of the model file)")
    
    # Change default when running on server
    parser.add_argument("--max-cells", type=int, default=5*int(1e6),
                        help="Maximum number of cells to simulate (default: 100,000)")
    parser.add_argument("--max-time", type=int, default=600,
                        help="Maximum simulation time in seconds (default: 600s i.e. 10 min)")
    parser.add_argument("--out-root", type=str, default=DEFAULT_OUT_ROOT,
                        help="Root directory for simulation output (default: %s)" % DEFAULT_OUT_ROOT)
    parser.add_argument("--pickle-steps", type=int, default=100,
                        help="Number of steps between saving simulation state (default: 100)")
    parser.add_argument("--dt", type=float, default=0.05,
                        help="Time step for simulation (default: 0.05)")
    parser.add_argument("--name", type=str, default=None,
                        help="Name of the output folder (default: <model>-<date>)")
    parser.add_argument("--platform", type=int, default=0,
                        help="OpenCL platform number (default: 0)")
    parser.add_argument("--device", type=int, default=0,
                        help="OpenCL device number (default: 0)")
    parser.add_argument("--log-every", type=int, default=50,
                        help="Print progress every N steps (default: 50)")
    parser.add_argument("--resume", type=str, default=None, metavar='PICKLE',
                        help="Continue a run from one of its pickles, fx. ~/cellmodeller/data/my_run/step-02500.pickle. "
                             "The model code and parameters saved in the pickle are used (no model file needed); "
                             "--max-cells and --param override them. Output goes to a new folder "
                             "(default: <old folder>_resume)")
    parser.add_argument("--list-devices", action='store_true',
                        help="List available OpenCL platforms and devices and exit")
    return parser.parse_args()


def list_devices():
    '''
    List available OpenCL platforms and devices.
    '''
    import pyopencl as cl
    for p, platform in enumerate(cl.get_platforms()):
        print('Platform %d: %s' % (p, platform.name))
        for d, device in enumerate(platform.get_devices()):
            print('    Device %d: %s (%s)' % (d, device.name, cl.device_type.to_string(device.type)))

def check_device_memory(sim):
    '''
    Exit if the model's OpenCL buffers do not fit on the device. OpenCL does not report this: buffers
    beyond the device memory are accepted, but the kernels then silently stop working (no contacts,
    no growth, cells read stale signals). The buffers scale with max_cells (~3.6 kB per cell).
    '''
    import pyopencl.array as cl_array
    device = sim.CLContext.devices[0]
    arrays = [v for obj in (sim.phys, sim.sig, sim.integ) if obj is not None
              for v in vars(obj).values() if isinstance(v, cl_array.Array)]
    total = sum(a.nbytes for a in arrays)
    largest = max(a.nbytes for a in arrays)
    print('OpenCL buffers: %.2f GB of %.2f GB device memory (largest buffer %.2f GB, device limit %.2f GB)'
          % (total/2**30, device.global_mem_size/2**30, largest/2**30, device.max_mem_alloc_size/2**30))
    if total > 0.9*device.global_mem_size or largest > device.max_mem_alloc_size:
        sys.exit('Error: the OpenCL buffers do not fit on %s - lower --max-cells (at most ~%d on this device)'
                 % (device.name, int(0.9*device.global_mem_size / total * int(sim.phys.max_cells))))


def main():
    args = parse_args()

    # When resuming, start from the parameters the run was made with (stored in the pickle)
    resume_data = None
    model_params = {}
    if args.resume:
        import pickle
        resume_path = os.path.abspath(os.path.expanduser(args.resume))
        with open(resume_path, 'rb') as f:
            resume_data = pickle.load(f)
        for name, value in resume_data.get('modelParams', {}).items():
            os.environ[name] = str(value)
            model_params[name] = str(value)

    # Set the maximum number of cells as an environment variable for the model to read
    os.environ['MAX_CELLS'] = str(args.max_cells)
    # Set the model specific parameters (--param NAME=VALUE) as environment variables as well
    model_params['MAX_CELLS'] = str(args.max_cells)
    for param in args.param:
        name, sep, value = param.partition('=')
        if not sep or not name:
            sys.exit('Error: --param must be given as NAME=VALUE, got %r' % param)
        os.environ[name] = value
        model_params[name] = value
    # Early exit conditions
    if args.list_devices:
        list_devices()
        return
    if args.model is None and resume_data is None:
        sys.exit('Error: a model file is required (or --resume PICKLE)')
    if resume_data is not None and len(resume_data['cellStates']) >= args.max_cells:
        sys.exit('Error: the pickle has %d cells, raise --max-cells above that' % len(resume_data['cellStates']))

    # Set up the output directory
    out_root = os.path.abspath(os.path.expanduser(args.out_root))

    # Check if the output directory exists i.e. contains a 'data' folder, if not exit with an error message
    if not os.path.isdir(os.path.join(out_root, 'data')):
        sys.exit('Output folder %s does not exist - create it first.' % os.path.join(out_root, 'data'))
    os.environ['CMPATH'] = out_root

    from CellModeller.Simulator import Simulator
    if resume_data is not None:
        # Rebuild the model from the code saved in the pickle, i.e. exactly the code of the run being resumed
        if args.model:
            print('Note: --resume uses the model code saved in the pickle, %s is ignored' % args.model)
        out_name = args.name or os.path.basename(os.path.dirname(resume_path)) + '_resume'
        sim = Simulator(resume_data['moduleName'], args.dt, outputDirName=out_name,
                        moduleStr=resume_data['moduleStr'],
                        clPlatformNum=args.platform, clDeviceNum=args.device, saveOutput=True)
        check_device_memory(sim)
        # Replace the freshly placed initial cells by the saved state
        sim.loadFromPickle(resume_data)
        # The pickle stores the step number before it was incremented, so continue with the next step
        sim.stepNum = resume_data['stepNum'] + 1
        print('Resumed from %s: step %d, %d cells' % (resume_path, resume_data['stepNum'], len(sim.cellStates)))
        del resume_data
    else:
        # Import the model by module name, with its folder on sys.path
        path, filename = os.path.split(os.path.abspath(args.model))
        modname = os.path.splitext(filename)[0]
        sys.path.insert(0, path)

        # Initialize the simulator with the specified parameters
        sim = Simulator(modname, args.dt, outputDirName=args.name,
                        clPlatformNum=args.platform, clDeviceNum=args.device, saveOutput=True)
        check_device_memory(sim)
    # Saved in every pickle, so loading one rebuilds the model (and its grid) with the same parameters
    sim.modelParams = model_params

    # Set the number of steps between saving simulation state if specified (should this not be coordinated with the model file?)
    if args.pickle_steps is not None:
        sim.pickleSteps = args.pickle_steps

    # Stopping point: stay a margin below the preallocated max_cells. One step can add ~1-3% more
    # cells, and CLBacterium silently skips divisions once its buffers are full.
    cell_limit = args.max_cells - max(256, int(0.05 * args.max_cells))

    print("Starting simulation with max_cells=%d (stopping at %d cells), max_time=%d seconds"
          % (args.max_cells, cell_limit, args.max_time))
    print("Writing output to: %s" % sim.outputDirPath)


    # Run the simulation loop until the stopping conditions are met
    start = time.time()
    while True:
        n_cells = len(sim.cellStates)
        time_elapsed = time.time() - start

        # Check if the maximum amount of time has been reached
        if args.max_time is not None and time_elapsed >= args.max_time:
            print("Reached maximum simulation time of %d seconds." % args.max_time)
            break

        # Check if the maximum number of cells has been reached
        if n_cells >= cell_limit:
            print("Reached maximum number of cells: %d" % n_cells)
            break

        # Step the simulation forward
        sim.step()

        # Log progress every N steps as specified by the user
        if sim.stepNum % args.log_every == 0:
            print('step %6d   cells %7d   elapsed %8.1f s' % (sim.stepNum, len(sim.cellStates), time.time() - start), flush=True)   

    # Final log message indicating the simulation has completed
    print('Done: %d steps, %d cells, %.1f s' % (sim.stepNum, len(sim.cellStates), time.time() - start), flush=True)


if __name__ == '__main__':
    main()

