# -*- coding: utf-8 -*-
"""


@author: Rahat
"""

from ast import operator
from operator import methodcaller
import os
import json
import math
import pandas as pd
import numpy as np

from dolfin import *

import time

from protocol import protocol as prot

from .dependencies.recode_dictionary import recode
from .mesh.mesh import MeshClass 
from .circulation.circulation import Circulation as circ
from .heart_rate.heart_rate import heart_rate as hr
from .dependencies.forms import Forms
from .dependencies.nsolver import NSolver
from .output_handler.output_handler import output_handler as oh
from .baroreflex import baroreflex as br
from .growth import growth as gr
from .perfusion import perfusion as perf
from .half_sarcomere import half_sarcomere as hs 
from .fiber_reorientation import fiber_reorientation as fr
from .dependencies.assign_local_coordinate_system import assign_local_coordinate_system as lcs

from mpi4py import MPI
# SARA: Self-contained buffered CSV I/O (no physics/helper module changes).
# INLINE_RAHAT_BUFFERED_HELPER_START
import re as _rahat_re
import shutil as _rahat_shutil

try:
    _rahat_string_types = (basestring,)
except NameError:
    _rahat_string_types = (str,)


def _rahat_output_option(config, name, default):
    value = config.get(name, default)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError('%s must have exactly one value' % name)
        return value[0]
    return value


def _rahat_positive_integer(config, name, default):
    value = _rahat_output_option(config, name, default)
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError('%s must be a positive integer' % name)
    return int(value)


def _rahat_field_list(config, name):
    fields = config.get(name, [])
    if not isinstance(fields, (list, tuple)):
        raise ValueError('%s must be a list of field names' % name)
    if any(not isinstance(f, _rahat_string_types) or not _rahat_re.match(
            r'^[A-Za-z_][A-Za-z0-9_.]*$', f) or (f in ('time', 'lx', 'ly', 'lz') and name == 'spatial_csv_fields')
            for f in fields):
        raise ValueError('%s has invalid field name (spatial time is automatic)' % name)
    if len(set(fields)) != len(fields):
        raise ValueError('%s contains duplicate fields' % name)
    return list(fields)


def _rahat_read_buffered_config(config):
    frequency = _rahat_positive_integer(config, 'frequency_n', 1)
    fields = _rahat_field_list(config, 'spatial_csv_fields')
    enabled = _rahat_output_option(config, 'save_spatial_data', bool(fields))
    if not isinstance(enabled, bool):
        raise ValueError('save_spatial_data must be true or false')
    if enabled != bool(fields):
        raise ValueError('Enable save_spatial_data and select a nonempty spatial_csv_fields list together')
    if enabled and _rahat_output_option(config, 'dumping_spatial_in_average', False):
        raise ValueError('Selected Gauss-point histories require dumping_spatial_in_average=false')
    if config.get('spatial_data_fields'):
        raise ValueError('In buffered mode use spatial_csv_fields, not legacy spatial_data_fields')
    # SARA: 0 retains the whole history; positive integers retain completed beats.
    last_n_cycles = _rahat_output_option(config, 'save_last_n_cycles', 0)
    if isinstance(last_n_cycles, bool) or int(last_n_cycles) != last_n_cycles or int(last_n_cycles) < 0:
        raise ValueError('save_last_n_cycles must be a nonnegative integer')
    last_n_cycles = int(last_n_cycles)
    if last_n_cycles and not enabled:
        raise ValueError('save_last_n_cycles requires selected spatial CSV fields')
    if _rahat_output_option(config, 'save_f0_history', False):
        raise ValueError('Select f01,f02,f03 CSV fields instead of save_f0_history')
    path = _rahat_output_option(config, 'output_data_path', None)
    if not isinstance(path, _rahat_string_types) or not path or os.path.basename(path) != 'data.csv':
        raise ValueError('Buffered output requires output_data_path ending in data.csv')
    return dict(mode='buffered', batch_size=_rahat_positive_integer(
        config, 'output_batch_size', 100),
        global_csv_frequency_n=_rahat_positive_integer(config, 'global_csv_frequency_n', frequency),
        spatial_csv_frequency_n=_rahat_positive_integer(config, 'spatial_csv_frequency_n', frequency),
        mesh_frequency_n=_rahat_positive_integer(config, 'mesh_frequency_n', frequency),
        save_spatial_data=enabled, save_last_n_cycles=last_n_cycles, selected_spatial_fields=fields,
        requested_global_fields=_rahat_field_list(config, 'global_csv_fields'),
        data_path=path)


def _rahat_validate_partition(dofmaps, total):
    maps = [np.asarray(m) for m in dofmaps]
    if not maps or total < 1 or any(m.ndim != 1 or m.dtype.kind not in 'iu' for m in maps):
        raise ValueError('Expected nonempty integral scalar quadrature partition')
    joined = np.concatenate(maps)
    if len(joined) != total or not np.array_equal(np.sort(joined), np.arange(total)):
        raise ValueError('Missing, duplicate or out-of-range global quadrature DOFs')
    return [m.astype(np.int64, copy=True) for m in maps]


def _rahat_assemble_output(rank_arrays, maps, total):
    """Assemble arrays whose last dimension is local DOF order."""
    if len(rank_arrays) != len(maps):
        raise ValueError('Missing MPI rank payload')
    first = np.asarray(rank_arrays[0], dtype=float)
    if first.ndim == 0:
        raise ValueError('Array expected, not scalar')
    result = np.empty(first.shape[:-1] + (total,), dtype=float)
    for values, ids in zip(rank_arrays, maps):
        values = np.asarray(values, dtype=float)
        if values.shape != first.shape[:-1] + (len(ids),):
            raise ValueError('Rank payload shape does not match its DOF map')
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite spatial output; refusing invalid batch')
        result[..., ids] = values
    return result


def _rahat_collective_check(comm, error, label):
    """Propagate local output-validation failures before collective I/O."""
    errors = comm.allgather(error)
    for rank, detail in enumerate(errors):
        if detail:
            raise RuntimeError('%s (rank %d): %s' % (label, rank, detail))


def _rahat_root_action(comm, action, label):
    error = None
    if comm.Get_rank() == 0:
        try:
            action()
        except Exception as exc:
            error = '%s: %s' % (exc.__class__.__name__, exc)
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError('%s: %s' % (label, error))


class _RahatBufferedOutput(object):
    def __init__(self, comm, config, total_steps, local_count, total_points,
                 dofmaps=None):
        self.comm = comm
        self.config = dict(config)
        self.rank = comm.Get_rank()
        self.total_steps = int(total_steps)
        self.local_count = int(local_count)
        self.total_points = int(total_points)
        self.fields = config['selected_spatial_fields']
        self.directory = os.path.abspath(os.path.dirname(config['data_path']) or '.')
        self.data_path = os.path.join(self.directory, 'data.csv')
        self.batch_size = config['batch_size']
        self.global_count = self.spatial_count = 0
        self.global_rows = self.spatial_rows = self.flushes = 0
        self.csv_seconds = 0.0
        self.failed = False
        self.global_columns = None
        self.maps = None
        if self.fields:
            self.maps = _rahat_validate_partition(dofmaps, self.total_points)
            if len(self.maps) != comm.Get_size() or len(self.maps[self.rank]) != local_count:
                raise ValueError('MPI rank count or local quadrature DOF count mismatch')
        self.spatial = dict((f, np.empty((self.batch_size, local_count), dtype=float))
                            for f in self.fields)
        self.spatial_times = np.empty(self.batch_size, dtype=float)
        # SARA: Rolling on-disk cycle cache, bounded by N completed + 1 open beat.
        self.last_n_cycles = int(config.get('save_last_n_cycles', 0))
        self.rolling_cycles = bool(self.fields and self.last_n_cycles)
        self.cycle_cache = os.path.join(self.directory, '.spatial_cycle_cache')
        self.completed_cycles = []
        self.current_cycle = None
        self.cycle_serial = 0
        self.previous_beat_signal = False
        self.spatial_rows_final = 0

    def prepare_directory(self, mesh_path=None):
        def action():
            # A unique output directory is mandatory, even after interrupted jobs.
            if os.path.exists(self.directory):
                if not os.path.isdir(self.directory) or os.listdir(self.directory):
                    raise RuntimeError('Output directory must be new or empty: ' + self.directory)
            else:
                os.makedirs(self.directory)
            if mesh_path:
                mesh_dir = os.path.abspath(mesh_path)
                if mesh_dir != self.directory and os.path.exists(mesh_dir):
                    if not os.path.isdir(mesh_dir) or os.listdir(mesh_dir):
                        raise RuntimeError('Mesh output directory must be new or empty: ' + mesh_dir)
                if not os.path.isdir(mesh_dir):
                    os.makedirs(mesh_dir)
            if self.rolling_cycles:
                os.makedirs(self.cycle_cache)
            self._metadata(False)
        _rahat_root_action(self.comm, action, 'Output directory preparation failed')

    def set_global_schema(self, global_data):
        def action():
            # Match legacy pandas dict column layout, including write_mode.
            columns = list(pd.DataFrame(global_data).columns)
            selected = self.config['requested_global_fields']
            if selected:
                unknown = set(selected)-set(columns)
                if unknown:
                    raise ValueError('Unknown global_csv_fields: ' + ', '.join(sorted(unknown)))
                keep = set(selected) | set(['time', 'write_mode'])
                columns = [c for c in columns if c in keep]
            if 'time' not in columns:
                raise ValueError('Global CSV requires time')
            self.global_columns = columns
            self._metadata(False)
        _rahat_root_action(self.comm, action, 'Global output schema failed')

    def write_reference(self, local_metadata):
        """Metadata values are (local_count,) or (local_count,3)."""
        if not self.fields:
            return
        error = None
        try:
            for name, array in local_metadata.items():
                array = np.asarray(array)
                if array.shape not in ((self.local_count,), (self.local_count, 3)):
                    raise ValueError('Invalid metadata shape: ' + name)
                if not np.isfinite(array).all():
                    raise ValueError('Nonfinite metadata: ' + name)
            if 'quadrature_dof' not in local_metadata:
                raise ValueError('Coordinates are mandatory')
        except Exception as exc:
            error = str(exc)
        _rahat_collective_check(self.comm, error, 'Reference metadata validation failed')
        ranks = self.comm.gather(local_metadata, root=0)
        def action():
            output = {}
            for name in local_metadata:
                output[name] = _rahat_assemble_output([np.asarray(r[name]).T for r in ranks],
                                        self.maps, self.total_points).T
                np.save(os.path.join(self.directory, name + '.npy'), output[name])
            ids = np.arange(self.total_points, dtype=np.int64)
            np.save(os.path.join(self.directory, 'quadrature_global_dof.npy'), ids)
            xyz = output['quadrature_dof']
            frame = pd.DataFrame(xyz, columns=['x', 'y', 'z'])
            frame.insert(0, 'global_dof', ids)
            frame.to_csv(os.path.join(self.directory, 'integration_points.csv'), index=False,
                         float_format='%.17g')
            # MyoFE-H convention: single immutable reference geometry row.
            for i, label in enumerate(('lx', 'ly', 'lz')):
                frame = pd.DataFrame(xyz[:, i].reshape((1, -1)), columns=ids)
                frame['time'] = 0.0
                frame.index = [0]
                frame.to_csv(os.path.join(self.directory, label + '_data.csv'),
                             float_format='%.17g')
        _rahat_root_action(self.comm, action, 'Reference metadata write failed')

    # SARA: Close and rotate actual heart-rate-controller cycles before
    # recording the boundary sample. The first observed beat opens a cycle.
    def _cycle_directory(self, cycle):
        return os.path.join(self.cycle_cache, 'cycle_%09d' % cycle['cycle_id'])

    def observe_beat(self, new_beat, step, timestamp, global_data):
        if not self.rolling_cycles:
            return
        error = None
        signal = False
        try:
            arr = np.asarray(new_beat)
            if arr.ndim != 0 or arr.dtype.kind not in 'biuf' or arr.item() not in (0, 1):
                raise ValueError('new_beat must be a scalar binary event from the heart-rate controller')
            signal = bool(arr.item())
            if not np.isfinite(timestamp):
                raise ValueError('Nonfinite cardiac-cycle timestamp')
        except Exception as exc:
            error = str(exc)
        # All ranks must make identical decisions before any collective flush.
        states = self.comm.allgather((error, int(step), timestamp, signal))
        if any(state[0] for state in states):
            raise RuntimeError('Invalid heart-rate beat signal: %s' % next(state[0] for state in states if state[0]))
        if any(state != states[0] for state in states):
            raise RuntimeError('MPI ranks disagree on cardiac-cycle boundary')
        boundary = signal and not self.previous_beat_signal
        self.previous_beat_signal = signal
        if not boundary:
            return
        # The boundary belongs to the new beat, not the beat being closed.
        self.flush(global_data)
        expired = []
        if self.current_cycle is not None:
            closed = dict(self.current_cycle)
            closed['end_step_exclusive'] = int(step)
            closed['end_time_exclusive'] = float(timestamp)
            self.completed_cycles.append(closed)
            expired = self.completed_cycles[:-self.last_n_cycles]
            self.completed_cycles = self.completed_cycles[-self.last_n_cycles:]
        self.cycle_serial += 1
        self.current_cycle = dict(cycle_id=self.cycle_serial, start_step=int(step),
                                  start_time=float(timestamp), rows=0)
        def action():
            os.makedirs(self._cycle_directory(self.current_cycle))
            # Commit the retained ledger before deleting no-longer-needed cycles.
            self._metadata(False)
            for cycle in expired:
                _rahat_shutil.rmtree(self._cycle_directory(cycle))
        try:
            _rahat_root_action(self.comm, action, 'Cardiac-cycle cache rotation failed')
        except RuntimeError:
            self.failed = True
            raise

    def spatial_sampling_enabled(self):
        return bool(self.fields) and (not self.rolling_cycles or self.current_cycle is not None)

    def put_spatial(self, values, timestamp):
        if self.rolling_cycles and self.current_cycle is None:
            raise RuntimeError('Spatial recording before first observed beat is not allowed')
        if self.spatial_count >= self.batch_size:
            raise RuntimeError('Spatial buffer overflow')
        if set(values) != set(self.fields):
            raise ValueError('Spatial extraction did not return exactly the requested fields')
        if not np.isfinite(timestamp):
            raise ValueError('Nonfinite timestamp')
        # Do not advance the buffer until all selected fields are valid.
        for f in self.fields:
            v = np.asarray(values[f], dtype=float)
            if v.shape != (self.local_count,) or not np.isfinite(v).all():
                raise ValueError('Invalid scalar quadrature vector for ' + f)
            self.spatial[f][self.spatial_count, :] = v
        self.spatial_times[self.spatial_count] = timestamp

    def append_frame(self, frame, path, offset, spatial=False):
        # Preserve Sara's MyoFE-H CSV index convention; actual times last.
        frame.index = (np.zeros(len(frame), dtype=int) if spatial else
                       np.arange(offset, offset + len(frame)))
        frame.to_csv(path, mode='a', header=not os.path.exists(path),
                     index=True, float_format='%.17g')

    def flush(self, global_data):
        if self.failed:
            raise RuntimeError('Output failed before; do not retry a possibly partial append')
        g = self.global_count
        s = self.spatial_count
        if not g and not s:
            return
        counts = self.comm.allgather((g, s))
        if any(c != counts[0] for c in counts):
            self.failed = True
            raise RuntimeError('MPI output counters differ; refusing to append')
        payloads = None
        if s:
            local = dict((f, self.spatial[f][:s, :].copy()) for f in self.fields)
            payloads = self.comm.gather(local, root=0)
        def action():
            start = time.time()
            if g:
                data = {}
                for name in self.global_columns:
                    v = global_data[name]
                    data[name] = np.full(g, v) if np.isscalar(v) else np.asarray(v)[:g]
                    if data[name].shape != (g,) or not np.isfinite(data[name]).all():
                        raise ValueError('Invalid global history: ' + name)
                frame = pd.DataFrame(data, columns=self.global_columns)
                self.append_frame(frame, self.data_path, self.global_rows)
            if s:
                for f in self.fields:
                    values = _rahat_assemble_output([p[f] for p in payloads], self.maps, self.total_points)
                    frame = pd.DataFrame(values, columns=np.arange(self.total_points))
                    frame['time'] = self.spatial_times[:s]
                    # SARA: Stage rolling-mode data in the current complete/partial cycle.
                    spatial_dir = (self._cycle_directory(self.current_cycle)
                                   if self.rolling_cycles else self.directory)
                    self.append_frame(frame, os.path.join(spatial_dir, f + '_data.csv'),
                                      self.spatial_rows, spatial=True)
            self.csv_seconds += time.time()-start
            # Commit marker only after every file was appended successfully.
            self._metadata(False, global_rows=self.global_rows+g,
                           spatial_rows=self.spatial_rows+s, flushes=self.flushes+1,
                           current_cycle_rows=(self.current_cycle['rows']+s
                                               if self.rolling_cycles and self.current_cycle is not None else None))
        try:
            _rahat_root_action(self.comm, action, 'Buffered append failed; files may have uncommitted tails')
        except RuntimeError:
            self.failed = True
            raise
        self.global_rows += g
        self.spatial_rows += s
        if self.rolling_cycles and self.current_cycle is not None:
            self.current_cycle['rows'] += s
        self.flushes += 1
        self.global_count = self.spatial_count = 0

    def _metadata(self, complete, **overrides):
        m = dict(self.config)
        m.pop('data_path', None)
        m['selected_global_fields'] = self.global_columns or []
        m.update(complete=bool(complete), global_rows_written=self.global_rows,
                 spatial_rows_written=self.spatial_rows, flushes=self.flushes,
                 csv_write_seconds=self.csv_seconds,
                 global_quadrature_points=self.total_points,
                 expected_global_rows=self.total_steps//self.config['global_csv_frequency_n']+1,
                 expected_spatial_rows=(self.total_steps//self.config['spatial_csv_frequency_n']+1
                                        if self.fields else 0),
                 time_convention='original Rahat output timestamp (post-solve state labeled by pre-increment time)',
                 spatial_index='legacy zero index; GP columns global scalar DOF; time last',
                 geometry='startup reference coordinates; topology/DOF remapping unsupported')
        if 'global_rows' in overrides:
            m['global_rows_written'] = overrides['global_rows']
        if 'spatial_rows' in overrides:
            m['spatial_rows_written'] = overrides['spatial_rows']
        if 'flushes' in overrides:
            m['flushes'] = overrides['flushes']
        # SARA: Distinguish staged rows from final CSV rows in rolling mode.
        if self.rolling_cycles:
            current = dict(self.current_cycle) if self.current_cycle is not None else None
            if current is not None and overrides.get('current_cycle_rows') is not None:
                current['rows'] = overrides['current_cycle_rows']
            kept = sum(cycle['rows'] for cycle in self.completed_cycles)
            m.update(spatial_retention_mode='last_completed_cycles',
                     spatial_rows_sampled_total=overrides.get('spatial_rows', self.spatial_rows),
                     spatial_rows_written=self.spatial_rows_final if complete else 0,
                     expected_spatial_rows=kept if complete else None,
                     completed_cycles_seen=max(0, self.cycle_serial-1),
                     retained_completed_cycles=list(self.completed_cycles),
                     completed_cycle_rows_retained=kept,
                     open_cycle=current,
                     open_cycle_excluded_from_final=True,
                     spatial_rows_staged=(0 if complete else kept+(current['rows'] if current else 0)),
                     retained_cycle_count=len(self.completed_cycles),
                     requested_completed_cycles=self.last_n_cycles,
                     requested_cycle_count_reached=len(self.completed_cycles)==self.last_n_cycles,
                     cycle_interval='[new_beat, next new_beat); pre-first-beat and final partial beat excluded',
                     spatial_final_files_ready=bool(complete))
        else:
            m.update(spatial_retention_mode='full_history', spatial_final_files_ready=bool(complete))
        path = os.path.join(self.directory, 'output_metadata.json')
        tmp = path + '.tmp'
        with open(tmp, 'w') as handle:
            json.dump(m, handle, indent=2, sort_keys=True)
        os.rename(tmp, path)

    # SARA: Publish only the last N completed cycles, without reading the
    # histories into RAM and without ever including the final partial beat.
    def _publish_completed_cycles(self):
        paths = []
        header = (',' + ','.join(str(i) for i in range(self.total_points)) + ',time\n').encode('ascii')
        for field in self.fields:
            destination = os.path.join(self.directory, field + '_data.csv')
            temporary = destination + '.tmp'
            with open(temporary, 'wb') as output:
                output.write(header)
                for cycle in self.completed_cycles:
                    expected = cycle['rows']
                    if not expected:
                        continue
                    source = os.path.join(self._cycle_directory(cycle), field + '_data.csv')
                    count = 0
                    with open(source, 'rb') as handle:
                        if handle.readline().rstrip(b'\r\n') != header.rstrip(b'\r\n'):
                            raise RuntimeError('Spatial cycle CSV columns changed: ' + field)
                        for line in handle:
                            if not line.endswith(b'\n'):
                                raise RuntimeError('Incomplete spatial cycle CSV row: ' + field)
                            output.write(line)
                            count += 1
                    if count != expected:
                        raise RuntimeError('Incorrect committed cycle row count: ' + field)
            paths.append((temporary, destination))
        for temporary, destination in paths:
            os.rename(temporary, destination)

    def finish(self, global_data):
        self.flush(global_data)
        if self.global_rows != self.total_steps//self.config['global_csv_frequency_n']+1:
            raise RuntimeError('Incorrect final global row count')
        if self.rolling_cycles:
            try:
                _rahat_root_action(self.comm, self._publish_completed_cycles,
                                   'Final completed-cycle CSV publication failed')
                self.spatial_rows_final = sum(cycle['rows'] for cycle in self.completed_cycles)
                _rahat_root_action(self.comm, lambda: self._metadata(True), 'Final metadata write failed')
            except RuntimeError:
                self.failed = True
                raise
            # Metadata is committed before cleanup; final CSVs are valid even
            # if scratch cleanup fails. Keep only final files on normal runs.
            if self.rank == 0:
                try:
                    _rahat_shutil.rmtree(self.cycle_cache)
                except Exception as exc:
                    print('Warning: final CSVs are complete, but cycle cache cleanup failed: %s' % exc)
                if len(self.completed_cycles) < self.last_n_cycles:
                    print('Warning: retained %d of %d requested completed cycles' %
                          (len(self.completed_cycles), self.last_n_cycles))
        else:
            expected_spatial = (self.total_steps//self.config['spatial_csv_frequency_n']+1
                                if self.fields else 0)
            if self.spatial_rows != expected_spatial:
                raise RuntimeError('Incorrect final spatial row count')
            _rahat_root_action(self.comm, lambda: self._metadata(True), 'Final metadata write failed')
# INLINE_RAHAT_BUFFERED_HELPER_END



class LV_simulation():
    """Class for running a LV simulation using FEniCS"""

    def __init__(self,comm, instruction_data):


        self.spatial_gr_data_fields = []
        self.spatial_myof_data_fields = []
        self.spatial_memb_data_fields = []
        self.spatial_hs_data_fields = []
        self.spatial_fiber_data_fields = []
        self.spatial_extra = []
        self.f0_values = []
        self.fdiff_values = []
        self.lcoord_values = []
        self.f_proj_value = []
        self.f_proj_CG_value = []
        self.traction_vector_value = []
        # Initialize spatial data field lists
        self.spatial_gr_data_fields = []
        self.spatial_myof_data_fields = []
        self.spatial_memb_data_fields = []
        self.spatial_hs_data_fields = []
        self.spatial_fiber_data_fields = []
        self.spatial_extra = []
        
        # After sim_data is created, add growth keys
        if hasattr(self, 'gr') and self.gr:
            growth_keys = [
                'gr_setpoint_sheet_normal', 'gr_setpoint_fiber', 'gr_setpoint_sheet',
                'gr_deviation_sheet_normal', 'gr_deviation_fiber', 'gr_deviation_sheet',
                'gr_stimulus_sheet_normal', 'gr_stimulus_fiber', 'gr_stimulus_sheet',
                'gr_local_theta_sheet_normal', 'gr_local_theta_fiber', 'gr_local_theta_sheet',
                'gr_global_theta_sheet_normal', 'gr_global_theta_fiber', 'gr_global_theta_sheet'
            ]
            
            # Add growth keys to sim_data if they don't exist
            if hasattr(self, 'sim_data'):
                for key in growth_keys:
                    if key not in self.sim_data:
                        # Initialize with zeros for the number of time steps
                        num_steps = len(self.sim_data[self.sim_data.keys()[0]])  # Get length from existing key
                        self.sim_data[key] = np.zeros(num_steps)

        # Check for model input first
        if not "model" in  instruction_data:
           return 
        self.instruction_data = instruction_data
        # Create a model dict for things that do not change during a simulation
        self.model = dict()
        # And a data dict for things that might
        self.data = dict()

        # Create the comminicator between cores
        self.comm = comm

        # Define half_sarcomere class to be used in initilizing 
        # function spaces, functions, and week form
        hs_struct = \
            instruction_data['model']['half_sarcomere']
        self.hs = hs.half_sarcomere(hs_struct)
        self.y_vec_length = len(self.hs.myof.y)

        # Initialize and define mesh objects (finite elements, 
        # function spaces, functions)
        self.mesh = MeshClass(self)

        
        # Initialize the solver object 
        #self.solver_params = self.mesh.model['solver_params']
        self.solver =  NSolver(self,self.mesh,comm)


        self.y_vec = \
            self.mesh.model['functions']['y_vec'].vector().get_local()[:]

        self.initialize_dof_mapping()
        if self.comm.Get_rank() == 0:
            print 'dof mapping on core 0'
            print self.dofmap
        self.initialize_integer_points()
        """ Create a data structure for holding """

        # half_sarcomere parameters spatially 
        # 4 comes from using degree 2
        #self.hs_params_mesh = dict()
        self.local_n_of_int_points = \
            4 * np.shape(self.mesh.model['mesh'].cells())[0]

    

        """ Calculate the total no of integration points"""
        # First on the root core
        self.global_n_of_int_points = \
            self.comm.reduce(self.local_n_of_int_points)
        # Then broadcast to all other cores
        self.global_n_of_int_points = \
            self.comm.bcast(self.global_n_of_int_points)

        """ Now generate a list (with len = total num of cores) """
        # that holds the num of integer points for each core
        self.int_points_per_core = \
                np.zeros(self.comm.Get_size())
        # Send local num of integer points to root core (i.e. 0)
        if self.comm.Get_rank() != 0:
            self.comm.send(self.local_n_of_int_points,dest = 0, tag = 1)
        else: # Root core recieves local num of int points from other cores
            self.int_points_per_core[0] = self.local_n_of_int_points
            for i in range(1,self.comm.Get_size()):
                self.int_points_per_core[i] = \
                    self.comm.recv(source = i, tag = 1)
        # Now broadcast the list to all cores
        self.int_points_per_core = \
            self.comm.bcast(self.int_points_per_core)

        if self.comm.Get_rank() == 1:
            print 'Total no if int points is %0.0f'\
                %self.global_n_of_int_points


        """ Generating arrays for holding half-sarcomere data"""
        # accross the mesh
        # Start with half-saromere length
        self.hs_length_list = self.mesh.hs_length_list
        # Delta half-sarcomere length
        self.delta_hs_length_list = np.zeros(self.local_n_of_int_points)
        # Active stress generated by cross-bridge cycling of myosin
        self.cb_stress_list = self.mesh.cb_stress_list
        # Passive stress in half-sarcomeres
        self.pass_stress_list = self.mesh.pass_stress_list

        """ Generating half-sarcomere object list"""
        self.hs_objs_list = []
        for i in np.arange(self.local_n_of_int_points):
            self.hs_objs_list.append(hs.half_sarcomere(hs_struct))
            #""" Assign the hs length according to what used in the mesh"""
            self.hs_objs_list[-1].data['hs_length'] = \
                self.hs_length_list[i]

            
        
        #### MM here we assign het params to the LV
            

        for key in ['k_1','k_3','k_on','cb_number_density','k_cb','x_ps']:
            dolfin_function = self.mesh.model['functions']['dolfin_functions'].get(key, None)

            #print("dolfin_functions",dolfin_function)

            if dolfin_function is None:
                continue
            
            dolfin_values = dolfin_function[-1].vector().get_local()
            
            for i in range(self.local_n_of_int_points):
                self.hs_objs_list[i].myof.data[key] = dolfin_values[i]
            
        #print("dolfin_functions",self.mesh.model['functions']['dolfin_functions'])



        '''for kk, vv in self.mesh.model['functions']['dolfin_functions'].items():
            if kk == "cb_number_density":
                
                cb_inf = 0 
                for i in np.arange(self.local_n_of_int_points):
                    self.hs_objs_list[i].myof.data[kk] = self.mesh.model['functions']['dolfin_functions']['cb_number_density'][-1].vector().get_local()[i]
                    if self.mesh.model['functions']['dolfin_functions']['cb_number_density'][-1].vector().get_local()[i] == 0:
                        cb_inf = cb_inf +1
                #print("cb_inf")    
                #print(cb_inf)
            if kk == "k_1":
                
                for i in np.arange(self.local_n_of_int_points):
                    self.hs_objs_list[i].myof.data[kk] = self.mesh.model['functions']['dolfin_functions']['k_1'][-1].vector().get_local()[i]
                    
            if kk == "k_on":
                
                for i in np.arange(self.local_n_of_int_points):
                    self.hs_objs_list[i].myof.data[kk] = self.mesh.model['functions']['dolfin_functions']['k_on'][-1].vector().get_local()[i]
                  '''  









        """ Handle the coordinates of quadrature (integer) points"""
        gdim = self.mesh.model['mesh'].geometry().dim()

        self.coord = self.mesh.model['function_spaces']['quadrature_space'].\
                tabulate_dof_coordinates().reshape((-1, gdim))
        if self.comm.Get_rank()!=0:
                self.comm.send(self.coord,dest=0,tag = 3)
        else:
            for i in range(1,self.comm.Get_size()):
                self.coord = \
                        np.append(self.coord,
                            self.comm.recv(source = i, tag = 3),axis = 0)


        self.handle_coordinates_of_geometry()

        
        
        self.handle_apex_contractility(instruction_data)

        
        self.handle_hs_visualization_on_mesh()

        #now build an array for storing radius of apex for local integer points
        self.apex_r_local = np.zeros(self.local_n_of_int_points)
        for i,j in enumerate(self.dofmap):
            self.apex_r_local[i] = self.apex_r[j]

        # Now start selecting the points and change the active properties
        if 'apex_contractility' in instruction_data['mesh']:
            apex_components = []
            for ci,comp in enumerate(instruction_data['mesh']['apex_contractility']['components']):
                apex_components.append(dict())
                for k in comp.keys():
                    apex_components[ci][k] = comp[k][0]
            
                # then apply
                indicies = np.where(self.apex_r<self.apex_r.max()*\
                    apex_components[ci]['radius_ratio'])

                mask = np.isin(self.dofmap,indicies)
                hs_list = np.array(self.hs_objs_list)

                for i,j  in enumerate(hs_list[mask]):
                    r = self.apex_r_local[mask][i]
                    if apex_components[ci]['level']=='myofilaments':
                        #j.myof.data[apex_components[ci]['variable']] *= \
                        #    apex_components[ci]['factor']
                        p = j.myof.data[apex_components[ci]['variable']]
                        j.myof.data[apex_components[ci]['variable']] = \
                            p * (1-apex_components[ci]['factor']) * r / \
                                (self.apex_r.max()*apex_components[ci]['radius_ratio']) + \
                                   p * apex_components[ci]['factor']
                    elif apex_components[ci]['level']=='memberanes':
                        #j.memb.data[apex_components[ci]['variable']] *= \
                        #    apex_components[ci]['factor']
                        p = j.memb.data[apex_components[ci]['variable']]
                        j.memb.data[apex_components[ci]['variable']] = \
                            p * (1-apex_components[ci]['factor']) * r / \
                                (self.apex_r.max()*apex_components[ci]['radius_ratio']) + \
                                   p * apex_components[ci]['factor']
######### MM note
## below loop is not overriding het assignment stuff since hs_obj is assigned sooner


        # assign the values from the half-sarcomere isntances
        # to spatial variables that baroreflex can regulate
        # (for visualizaton purpose)

        
        for p in ['k_1','k_3','k_on','cb_number_density','k_cb','x_ps'] :
        #for p in ['k_1','k_3','k_on','k_cb'] :   
            for i, h in enumerate(self.hs_objs_list):
                self.mesh.data[p][i] = h.myof.data[p]
            self.mesh.model['functions'][p].vector()[:] = \
                  self.mesh.data[p]
        for p in ['k_act','k_serca']:
            for i, h in enumerate(self.hs_objs_list):
                self.mesh.data[p][i] = h.memb.data[p]
            self.mesh.model['functions'][p].vector()[:] = \
                  self.mesh.data[p]

 
        rank_id = self.comm.Get_rank()
        print '%0.0f integer points have been assigned to core %0.0f'\
             %(self.local_n_of_int_points,rank_id)
        self.local_n_of_elements = self.mesh.model['mesh'].num_cells()
        self.global_n_of_elements = \
            self.comm.reduce(self.local_n_of_elements)
        # Then broadcast to all other cores
        self.global_n_of_elements = \
            self.comm.bcast(self.global_n_of_elements)
        if self.comm.Get_rank() == 0:
            print 'Mesh contains %0.0f elements' %(self.global_n_of_elements)
        """ Create a circulatory system object"""
        circ_struct = instruction_data['model']['circulation']
        self.circ = circ(circ_struct,self.mesh)
        self.reference_LV_vol = self.circ.data['v'][-1]

        if self.comm.Get_rank() == 0:
            print self.circ.data['v']

        self.data['myocardium_vol'] = \
            assemble(1.0*dx(domain = self.mesh.model['mesh']), 
                    form_compiler_parameters={"representation":"uflacs"})
        """ Create a heart-rate object"""
        hr_struct = instruction_data['heart_rate']
        self.hr = hr(hr_struct)
        self.data['heart_rate'] = \
            self.hr.return_heart_rate()
        
        """ Initialize simulation time and counter"""
        self.data['time'] = 0
        self.data['new_beat'] = 0
        self.t_counter = 0
        self.end_diastolic = 0

        """ If requried, create the baroreceptor"""
        self.data['baroreflex_active'] = 0
        self.data['baroreflex_setpoint'] = 0
        if ('baroreflex' in instruction_data['model']):
            self.br = br.baroreflex(instruction_data['model']['baroreflex'],
                                    self,
                                    self.circ.data['pressure_arteries'])
        else:
            self.br = []

        """ If required, create the coronary perfusion model """
        if ('perfusion' in instruction_data['model']):
            # p[0] is the aorta compartment.  The coronary ostia sit in the
            # aortic root, upstream of the systemic arterial resistance, so
            # the inlet is aortic and not arterial pressure.
            self.perf = perf.perfusion(instruction_data['model']['perfusion'],
                                       self,
                                       self.circ.data['p'][0])
        else:
            self.perf = []
        # If required, create the growth object
        if 'growth' in instruction_data['model']:
            if self.comm.Get_rank() == 0:
                print 'Initializing growth module'
            self.gr = gr.growth(instruction_data['model']['growth'],
                                self)
        else:
            self.gr = [] 
        # If required, create the vad object
        self.va = []


        """ Fiber reorientation is disabled: fibers are static after initialization """
        self.fr = []
        if ('fiber_reorientation' in instruction_data['model']) and self.comm.Get_rank() == 0:
            print 'fiber_reorientation module is disabled. Using static initialized fiber architecture.'



        
        self.infarct = 0
        self.infarct_regions = [] 
        self.border_zone_regions = []
        if 'infarct' in instruction_data['mesh']:
            if self.comm.Get_rank() == 0:
                print 'Initializing infarct module'
            self.infarct = 1

        ## container for fiber reorientation_ hardcoded as was not working in initialization
        # for num of time step here  instruction is used not prot(modeling protocol) as it prot is not defined yet (def in run simulation)
        # to include initial fiber as zero time step, size of below mattrix is no_of_time_steps+1
        # SARA: The original full-history writer is commented out. Omit this
        # dormant time-scaled allocation only in explicitly buffered mode.
        if _rahat_output_option(instruction_data.get('output_handler', {}), 'output_mode',
                         'legacy') == 'buffered':
            self.f0_vs_time_array = None
        else:
            self.f0_vs_time_array = np.zeros((self.global_n_of_int_points,3,int(instruction_data['protocol']['no_of_time_steps'][0])+1))
        self.fdiff_mag = []    
        self.fdiff_ang = [] 
        self.f0_mag = [] 


        """self.mesh.model['functions']['LVCavityvol'].vol = \
            self.mesh.model['uflforms'].LVcavityvol()
        lv_vol = self.mesh.model['uflforms'].LVcavityvol()
        #lv_p = 0.0075*self.mesh.model['uflforms'].LVcavitypressure()
        expression_vol = self.mesh.model['functions']['LVCavityvol'].vol 
                        
        if self.comm.Get_rank() == 0: 
            print 'lv vol right before starting'
            print lv_vol
            print "expression vol before starting"
            print expression_vol
                            
        self.solver.solvenonlinear()"""

        self.sff_tracker = []
        Sff = project(self.mesh.model['functions']['Sff'], 
                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]
        self.data['sff_mean']= Sff

        self.data['alpha_f'] = project(self.mesh.model['functions']['alpha_f'], 
                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]
        inner_p = inner(self.mesh.model['functions']['f0'],
                        self.mesh.model['functions']['total_stress']*\
                            self.mesh.model['functions']['f0'])

        #total_stress = project(inner_p,self.mesh.model['function_spaces']['growth_scalar_FS'],
        #                    form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]   
        #self.data['total_stress_spatial'] = total_stress
    def create_data_structure(self,no_of_data_points, frequency = 1):
        """ returns a data frame from the data dicts of each component """

        # First build up the field data
        # Prune some fields from the self_data
        sk = []
        for k in self.circ.data.keys():
            if (k not in ['p','v','s','compliance','resistance','f']):
                sk.append(k)

        data_fields = sk + \
            list(self.data.keys()) + \
            list(self.hr.data.keys()) 
            #list(self.circ.data.keys()) 
            #list(self.hs.data.keys()) + \
            #list(self.hs.memb.data.keys()) + \
            #list(self.hs.myof.data.keys()) + \
            #['write_mode']

        # Add in fields from optional modules
        if (self.br != []):
            data_fields = data_fields + list(self.br.data.keys())

        if (self.perf != []):
            data_fields = data_fields + list(self.perf.data.keys())
        
        if self.gr: 
            for f in list(self.gr.data.keys()):
                if f.split('_')[-1] == 'active':
                    data_fields.append(f)

        if (self.va != []):
            data_fields = data_fields + list(self.va.data.keys())
        if (self.fr != []):
            data_fields = data_fields + list(self.fr.data.keys())
        # Now start define the data holder
        rows = int(no_of_data_points/frequency) + 1 # 1 for time zero
        #sim_data = pd.DataFrame()
        #z = np.zeros(no_of_data_points)

        sim_data = dict()
        for f in data_fields:
            #print f
            sim_data[f] = np.zeros(rows)
            #s = pd.Series(data=z, name=f)
            #sim_data = pd.concat([sim_data, s], axis=1)

        return sim_data

    def create_data_structure_for_spatial_variables(self,no_of_data_points, 
                                                    num_of_int_points, 
                                                    spatial_data_fields = [],
                                                    in_average = False,
                                                    frequency = 1):
        """ return a data structure for each spatial variables, specially for MyoSim parameters"""
        if self.comm.Get_rank() == 0:
            print 'creating spatial sim data'
        
        rows = int(no_of_data_points/frequency) +1 # 1 for time zero
        i = np.zeros(rows)
        c = np.arange(num_of_int_points)

        data_field = []
        self.spatial_myof_data_fields = []
        self.spatial_memb_data_fields = []
        self.spatial_hs_data_fields = []

        self.spatial_fiber_data_fields = []

        self.spatial_gr_data_fields = []

        self.spatial_extra = []


        if spatial_data_fields:
            # create data fileds based on what user has asked
            print('data fields used from json')
            for sd in spatial_data_fields:
                if sd['level'][0] == 'half_sarcomeres':
                    for f in sd['fields']:
                        self.spatial_hs_data_fields.append(f)   
                if sd['level'][0] == 'myofilaments':
                    for f in sd['fields']:
                        self.spatial_myof_data_fields.append(f)
                if sd['level'][0] == 'membranes':
                    for f in sd['fields']:
                        self.spatial_memb_data_fields.append(f)
                if sd['level'][0] == 'fiber':
                    for f in sd['fields']:
                        self.spatial_fiber_data_fields.append(f)
        else:
            # create default data fields
            self.spatial_hs_data_fields = list(self.hs.data.keys())
            self.spatial_myof_data_fields = list(self.hs.myof.data.keys())#['M_SRX','M_DRX','M_FG','n_off','n_on','n_overlap',
                                                #'n_bound']
            
            self.spatial_memb_data_fields = list(self.hs.memb.data.keys())#['Ca_cytosol','Ca_SR']


            '''for f in ['f01','f02','f03','s01','s02','s03','n01','n02','n03','lx','ly','lz','endo_dist',
                      'eccx','eccy','eccz','errx','erry','errz','ellx','elly','ellz', 'fr_angle']:'''
            ##S0 and n0 is not saved for storage efficievy    
            for f in ['f01','f02','f03','lx','ly','lz','endo_dist',
                      'eccx','eccy','eccz','errx','erry','errz','ellx','elly','ellz'
                      ,'fr_angle','dx','dy','dz']:  

                self.spatial_fiber_data_fields.append(f)

            for f in ['active_stress','total_passive','myofiber_passive',
                      'Sff_mesh','bulk_passive','incomp_stress',
                      'cb_number_density','k_1','hs_length',
                      'fiber_strain','I1','I4f','Ell','Err','Ecc']:
                self.spatial_extra.append(f)
            
            

        data_field = self.spatial_hs_data_fields +\
                        self.spatial_myof_data_fields+\
                            self.spatial_memb_data_fields+\
                            self.spatial_fiber_data_fields+\
                            self.spatial_extra
        





        ### to save resutls space, here we save less results
        '''data_field = self.spatial_fiber_data_fields+\
                            self.spatial_extra'''
                            

        if (self.gr != [] ):
            
            for k in self.gr.data.keys():
                if k in ['gr_local_theta_fiber','gr_global_theta_fiber','gr_stimulus_fiber','gr_setpoint_fiber','gr_deviation_fiber',
                        'gr_local_theta_sheet','gr_global_theta_sheet','gr_stimulus_sheet','gr_setpoint_sheet','gr_deviation_sheet',
                        'gr_local_theta_sheet_normal','gr_global_theta_sheet_normal','gr_setpoint_sheet_normal',
                        'gr_stimulus_sheet_normal','gr_deviation_sheet_normal',]:
                    
                #MM for growth along the fiber below params are saved 
                    '''if k in ['gr_local_theta_fiber','gr_global_theta_fiber','gr_stimulus_fiber','gr_setpoint_fiber','gr_deviation_fiber',
                    ]:'''
    
                    self.spatial_gr_data_fields.append(k)

            data_field = self.spatial_hs_data_fields +\
                        self.spatial_myof_data_fields+\
                        self.spatial_memb_data_fields+ \
                        self.spatial_fiber_data_fields+ \
                        self.spatial_gr_data_fields+\
                            self.spatial_extra
            
            #MM here is version for just Growth and remodling
            
            '''data_field = self.spatial_fiber_data_fields+\
                         self.spatial_gr_data_fields+\
                            self.spatial_extra'''

        if in_average:
            spatial_data = pd.DataFrame()
            data_field.append('time')
            data_field = data_field + ['Sff','sff_mean','alpha_f','total_stress_spatial']

            # Remove repeated field names. 'hs_length', 'k_1' and
            # 'cb_number_density' appear both in the default hs/myof keys and
            # in spatial_extra. Duplicate column names make the old pandas in
            # the container crash on the first .at[] write
            # ('BlockManager' object has no attribute 'T').
            unique_fields = []
            for f in data_field:
                if f not in unique_fields:
                    unique_fields.append(f)
            data_field = unique_fields

            for f in data_field:
                s = pd.Series(data=np.zeros(rows), name=f)
                spatial_data = pd.concat([spatial_data, s], axis=1)
                #spatial_data[f]['time'] = pd.Series()
            
        else:
            spatial_data = dict()
            for f in data_field:
                spatial_data[f] = pd.DataFrame(0,index = i,columns=c)
            for f in ['Sff','sff_mean','alpha_f','total_stress_spatial']:
                spatial_data[f] = pd.DataFrame(0,index = i,columns=c)
                #spatial_data[f]['time'] = pd.Series(0)
        if self.comm.Get_rank() == 0:
            print 'spatial simulation data is created'

        return spatial_data

    def run_simulation(self,protocol_struct,output_struct=[]):

        


        self.prot = prot.protocol(protocol_struct)

        self.l_f00 = self.mesh.model['functions']['f00'].vector().get_local()[:] # this should be localized here sice at the end to time loop this function space also reorients automatially. to save initial fiber it should be saved here
        



        # First setup the protocol for creating output data holders
        spatial_data_fields = []
        self.spatial_data_to_mean = False
        self.dumping_data_frequency = 1
        if output_struct:
            if 'spatial_data_fields' in output_struct:
                spatial_data_fields = output_struct['spatial_data_fields']
            if 'dumping_spatial_in_average' in output_struct:
                if output_struct['dumping_spatial_in_average'][0] == True:
                    self.spatial_data_to_mean = True
            if 'frequency_n' in output_struct:
                self.dumping_data_frequency = \
                    output_struct['frequency_n'][0]


        # SARA: Opt-in bounded-memory buffers; retain original legacy mode.
        mode = _rahat_output_option(output_struct or {}, 'output_mode', 'legacy')
        if mode not in ('legacy', 'buffered'):
            raise ValueError('output_mode must be legacy or buffered')
        self.optimized_output = mode == 'buffered'
        if self.optimized_output:
            self._buffered_setup(output_struct)
        else:
            # Define simulation data holders for storing 
            # 1-D variables (pressure, volume, etc.)
            if self.comm.Get_rank() == 0:
                self.sim_data = \
                        self.create_data_structure(self.prot.data['no_of_time_steps'],
                                                    frequency = self.dumping_data_frequency )

            # Now define data holder for spatial variables.
            # Create local data holders for spatial varibles on each core
            self.local_spatial_sim_data = \
                self.create_data_structure_for_spatial_variables(self.prot.data['no_of_time_steps'],
                                                                    self.local_n_of_int_points,
                                                                    spatial_data_fields = spatial_data_fields,
                                                                    in_average = self.spatial_data_to_mean,
                                                                    frequency = self.dumping_data_frequency)
            # Create a global data holder for spatial variables 
            # on root core (i.e. 0)
            if self.comm.Get_rank() == 0:
                self.spatial_sim_data = \
                    self.create_data_structure_for_spatial_variables(self.prot.data['no_of_time_steps'],
                                                                    self.global_n_of_int_points,
                                                                    spatial_data_fields = spatial_data_fields,
                                                                    in_average = self.spatial_data_to_mean,
                                                                    frequency = self.dumping_data_frequency)
        # Step through the simulation
        self.t_counter = 0
        self.write_counter = 0
        self.envelope_counter = 0

        # Initilize the output mesh files if any
        self.total_disp_file = [] 
        self.output_data_str = [] 
        self.mesh_obj_to_save = []
        if output_struct:
            if 'mesh_output_path' in output_struct:
                mesh_out_path = output_struct['mesh_output_path'][0]
                # Cehck the output path
                if self.comm.Get_rank() == 0:
                    self.check_output_directory_folder(path = mesh_out_path)
                
                # SARA: Avoid creating a mesh writer for an empty buffered mesh list.
                if ("mesh_object_to_save" in output_struct and
                        (not self.optimized_output or output_struct["mesh_object_to_save"])):
                    if self.comm.Get_rank() == 0:
                        print 'mesh obj is defined'
                    self.mesh_obj_to_save = output_struct['mesh_object_to_save']
                    # start creating file for mesh objects
                    file_path = os.path.join(mesh_out_path,'solution.xdmf') 
                    self.solution_mesh = XDMFFile(mpi_comm_world(),file_path)
                    self.solution_mesh.parameters.update({"functions_share_mesh": True,
                                            "rewrite_function_mesh": False})

                    
                    Quadelem = FiniteElement("Quadrature", tetrahedron, degree=2, quad_scheme="default")
                    Quadelem._quad_scheme = 'default'
                    Quad = FunctionSpace(self.mesh.model['mesh'], Quadelem)

                    FE_DG0 = FiniteElement("DG",self.mesh.model['mesh'].ufl_cell(),0)
                    FS_DG0 = FunctionSpace(self.mesh.model['mesh'],FE_DG0)

                    # if multiple cores are being used then save
                    # a mesh object to visualize core assignments
                    if self.comm.Get_size()>1:
                        self.mesh_path_for_mpi = mesh_out_path
                        xdmf = XDMFFile(mesh_out_path+"/mesh_with_mpi" + ".xdmf")
                        xdmf.write(self.mesh.model['functions']['core_ranks'])
                        xdmf.close()


                    for m in self.mesh_obj_to_save:
                        if m == 'displacement':
                            temp_obj = self.mesh.model['functions']['w'].sub(0)
                        if m == 'hs_length':
                            temp_obj = project(self.mesh.model['functions']['hsl'], 
                                                self.mesh.model['function_spaces']["scalar"],
                                                form_compiler_parameters={"representation":"uflacs"})
                        
                       

                        if m in ['k_1','k_3','k_on','k_act','k_serca','fiber_strain','Ell','Err','Ecc']:
                            temp_obj = project(self.mesh.model['functions'][m], 
                                                self.mesh.model['function_spaces']["scalar"])

                            

                        if m in ['k_1_DG0']:
                            temp_obj = project(self.mesh.model['functions']["k_1"], 
                                                FS_DG0)
                        
                        if m in ['x_ps_DG0']:
                            temp_obj = project(self.mesh.model['functions']["x_ps"], 
                                                FS_DG0)
                            
                        if m == 'cb_number_density_DG0':
                            temp_obj = project(self.mesh.model['functions']["cb_number_density"], 
                                                FS_DG0)

                        if m == 'cb_number_density':
                            temp_obj = project(self.mesh.model['functions']["cb_number_density"], 
                                                self.mesh.model['function_spaces']["scalar"])



                        if m == 'active_stress':
                            temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['Pactive']*
                                        self.mesh.model['functions']['f0']),
                                        self.mesh.model['function_spaces']["scalar"],
                                        form_compiler_parameters={"representation":"uflacs"})
                            

                        if m == 'active_stress_DG0':
                            temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['Pactive']*
                                        self.mesh.model['functions']['f0']),
                                        FS_DG0,form_compiler_parameters={"representation":"uflacs"})
                            

                        if m == 'reorienting_angle':

                            fdiff_ang= Function(Quad)   
                            finite_element_R0 = FiniteElement("DG",self.mesh.model['mesh'].ufl_cell(),0)
                            finite_elemet_R00 = FunctionSpace(self.mesh.model['mesh'],finite_element_R0)

                            temp_obj = project(fdiff_ang,finite_elemet_R00)

    
                        if m == 'c_param_DG0':

                            temp_obj = project(self.mesh.model['functions']['dolfin_functions']["passive_params"]["c"][-1],FS_DG0)
                            #File(self.instruction_data["output_handler"]['mesh_output_path'][0] + "c_param.pvd") << project(self.mesh.model['functions']['dolfin_functions']["passive_params"]["c"][-1],FunctionSpace(self.mesh.model['mesh'],"DG",0))

                        if m == 'bt_param_DG0':

                            temp_obj = project(self.mesh.model['solver_params']['bt'][-1],FS_DG0)

                        if m == 'c2_param_DG0':

                            temp_obj = project(self.mesh.model['solver_params']['c2'][-1],FS_DG0)


                        if m == 'c_param':
                            temp_obj = project(self.mesh.model['functions']['dolfin_functions']["passive_params"]["c"][-1],self.mesh.model['function_spaces']["scalar_CG"])
                        
  
                        if m == 'fiber_direction':
                            
                            Velem0 = VectorElement("CG",self.mesh.model['mesh'].ufl_cell(), 1, quad_scheme="default")
                            Velem0._quad_scheme = 'default'
                            Velem_FS = FunctionSpace(self.mesh.model['mesh'],Velem0)
                            temp_obj = project(self.mesh.model['functions']['f0'],Velem_FS)


                        if m == 'endo_distance':

                            temp_obj =  project(self.mesh.model['functions']['endo_dist'],self.mesh.model['function_spaces']["scalar"])

                        if m == 'Transverse_Angle':

                            self.TA= Function(Quad) 
                            temp = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ell'].vector().array().reshape((-1,3)))
                            temp2 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ecc'].vector().array().reshape((-1,3)))
                            temp3 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['err'].vector().array().reshape((-1,3)))
                            self.TA.vector()[:] = (180/np.pi)*(np.arctan(temp3/temp2))

                            temp_obj =  project(self.TA,FS_DG0)


                
                        if m == 'Helical_Angle':

                            self.HA= Function(Quad) 
                            temp = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ell'].vector().array().reshape((-1,3)))
                            temp2 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ecc'].vector().array().reshape((-1,3)))
                            temp3 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['err'].vector().array().reshape((-1,3)))
                            self.HA.vector()[:]  = (180/np.pi)*(np.arctan(temp/temp2))

                            temp_obj =  project(self.HA,FS_DG0)
                        

                        if m == 'total_stress':
                            temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['total_stress']*
                                        self.mesh.model['functions']['f0']),
                                        self.mesh.model['function_spaces']["scalar"],
                                        form_compiler_parameters={"representation":"uflacs"})
                            
                        if m == 'total_stress_vector':

                            Velem0 = VectorElement("CG",self.mesh.model['mesh'].ufl_cell(), 1, quad_scheme="default")
                            Velem0._quad_scheme = 'default'
                            Velem_FS = FunctionSpace(self.mesh.model['mesh'],Velem0)

                            temp_obj = project((self.mesh.model['functions']['total_stress']*self.mesh.model['functions']['f0']),Velem_FS,
                                        form_compiler_parameters={"representation":"uflacs"})
                            
                        if m == 'total_passive':
                            temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['passive_total_stress']*
                                        self.mesh.model['functions']['f0']),
                                        self.mesh.model['function_spaces']["scalar_for_active"],
                                        form_compiler_parameters={"representation":"uflacs"})
                        if m == 'myofiber_passive':
                            temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['Sff']*
                                        self.mesh.model['functions']['f0']),
                                        self.mesh.model['function_spaces']["scalar_for_active"],
                                        form_compiler_parameters={"representation":"uflacs"})


                        if m in ['local_theta_vis_fiber','local_theta_vis_sheet','local_theta_vis_sheet_normal',
                                'global_theta_vis_fiber','global_theta_vis_sheet','global_theta_vis_sheet_normal'
                                'stimulus_fiber', 'stimulus_sheet', 'stimulus_sheet_normal',
                                'deviation_fiber', 'deviation_sheet','deviation_sheet_normal',
                                'setpoint_fiber','setpoint_sheet','setpoint_sheet_normal'] and \
                                    'growth' in self.instruction_data['model']:

                                temp_obj = project(self.mesh.model['functions'][m],
                                                self.mesh.model['function_spaces']["scalar_for_growth"],
                                                form_compiler_parameters={"representation":"uflacs"})

                        

                        if m == 'facetboundaries':
                            xdmf = XDMFFile(mesh_out_path+"/facet_boundaries" + ".xdmf")
                            xdmf.write(self.mesh.model['functions']['facetboundaries'])
                            xdmf.close()
                        else:
                            temp_obj.rename(m,'')
                            self.solution_mesh.write(temp_obj,0)

            if 'growth_mesh_path' in output_struct:
                # create mesh object and visualize the growth of reference config
                path = output_struct['growth_mesh_path'][0]
                self.growth_path = path
                file_path = os.path.join(path,'growth.xdmf')

                self.growth_mesh = XDMFFile(mpi_comm_world(),file_path)
                self.growth_mesh.parameters.update({"functions_share_mesh": True,
                                            "rewrite_function_mesh": True})
                #temp_obj = self.mesh.model['functions']['w'].sub(0)
                #temp_obj.rename('Dis','')
                self.growth_mesh.write(self.mesh.model['mesh'],0)


            if 'output_data_path' in output_struct:
                self.output_data_str = output_struct['output_data_path'][0]
                if self.comm.Get_rank() == 0: 
                    self.check_output_directory_folder(path = self.output_data_str)
        
        self.cnt = 0  #### out of time loop

        # SARA: Collective output failure handling and final buffer flush.
        if self.optimized_output:
            for i in np.arange(self.prot.data['no_of_time_steps']+1):
                runtime_error = None
                try:
                    self.implement_time_step(self.prot.data['time_step'])
                except Exception as exc:
                    runtime_error = '%s: %s' % (exc.__class__.__name__, exc)
                # All participants that reach this boundary agree on failure.
                # MPI process loss or failure inside a collective cannot be
                # recovered by a Python output writer; see README.
                errors = self.comm.allgather(runtime_error)
                if any(errors):
                    if not self.buffered.failed:
                        self.buffered.flush(self.sim_data)
                    raise RuntimeError('Buffered simulation stopped: %s' %
                                       next(e for e in errors if e))
            self.buffered.flush(self.sim_data)
            # Close normal XDMF handles before marking successful completion.
            if hasattr(self, 'solution_mesh'):
                self.solution_mesh.close()
            if hasattr(self, 'growth_mesh'):
                self.growth_mesh.close()
            self.buffered.finish(self.sim_data)
            return

        for i in np.arange(self.prot.data['no_of_time_steps']+1):
            #self.implement_time_step(self.prot.data['time_step'])
            
            try:
                self.implement_time_step(self.prot.data['time_step'])
            except RuntimeError: 
                print "RuntimeError happend"
                self.handle_output(output_struct)
                return
        
            if i % 1000 == 0:
                self.handle_output(output_struct)
        

        # Now build up global data holders for 
        # spatial variables if multiple cores have been used
        self.handle_output(output_struct)
       

    def implement_time_step(self, time_step):
        """ Implements time step """







        if self.comm.Get_rank() == 0:
            print '******** NEW TIME STEP ********'
            print (self.data['time'])
            print 'Myocardium Vol is: %f' %self.data['myocardium_vol']
        
            if (self.t_counter % 10 == 0):
                print('Sim time (s): %.00f  %.0f%% complete' %
                    (self.data['time'],
                    100*self.t_counter/self.prot.data['no_of_time_steps']))

                vol, press, flow = self.return_system_values()
                

                print(json.dumps(vol, indent=4))
                print(json.dumps(press, indent=4))
                print(json.dumps(flow, indent=4))
        
        # Update circulation and FE function for LV cavity volume
        self.circ.data['v'] = \
                self.circ.evolve_volume(time_step, self.circ.data['v'])

        #update regurgitant volvumes
        reg_volumes = self.circ.evolve_regurgitant_volumes(time_step, self.circ.data['v'])
        self.circ.data['mitral_reg_volume'] = reg_volumes[0]
        self.circ.data['aortic_reg_volume'] = reg_volumes[-1]



        # Check for baroreflex and implement
        if (self.br):
            self.data['baroreflex_active'] = 0
            for b in self.prot.baro_activations:
                if ((self.t_counter >= b.data['t_start_ind']) and
                        (self.t_counter < b.data['t_stop_ind'])):
                    self.data['baroreflex_active'] = 1




            self.br.implement_time_step(self.circ.data['pressure_arteries'],
                                        time_step,
                                        reflex_active=
                                        self.data['baroreflex_active'])

            #now update the function for spatial controlled parameters  
            for p in ['k_1','k_3','k_on','k_act','k_serca']:
                self.mesh.model['functions'][p].vector()[:] = \
                  self.mesh.data[p]


        self.data['myocardium_vol'] = \
            assemble(1.0*dx(domain = self.mesh.model['mesh']), 
                    form_compiler_parameters={"representation":"uflacs"})

        # check for any perturbation
        for p in self.prot.perturbations:
            if (self.t_counter >= p.data['t_start_ind'] and 
                self.t_counter < p.data['t_stop_ind']):
                if 'increment' in  p.data.keys():
                    if p.data['level'] == 'circulation':
                        self.circ.data[p.data['variable']] += \
                            p.data['increment']
                    elif p.data['level'] == 'baroreflex':
                        self.br.data[p.data['variable']] += \
                            p.data['increment']

                    elif p.data['level'] == 'fiber_reorientation':
                        if self.fr:
                            self.fr.data[p.data['variable']] += \
                                p.data['increment']


                    elif p.data['level'] == 'myofilaments':
                        for j in range(self.local_n_of_int_points):
                            self.hs_objs_list[j].myof.data[p.data['variable']] +=\
                                p.data['increment']
                    elif p.data['level'] == 'membranes':
                        for j in range(self.local_n_of_int_points):
                            self.hs_objs_list[j].memb.data[p.data['variable']] +=\
                                p.data['increment']
                elif 'precentage_change' in p.data.keys():
                    if p.data['level'] == 'growth':
                        self.gr.data[p.data['variable']] += \
                            self.gr.data[p.data['variable']] * p.data['precentage_change']


        if self.infarct: 
            for i in self.prot.infarct_activation:
                if (self.t_counter >= i.data['t_start_ind'] and 
                    self.t_counter < i.data['t_stop_ind']):
                    if self.t_counter == i.data['t_start_ind']:
                        self.infarct_regions, self.border_zone_regions = \
                            self.handle_infarct(self.instruction_data['mesh']['infarct'])
                    if self.infarct_model['level']== 'myofilaments':
                        for r in self.infarct_regions:
                            self.hs_objs_list[r].myof.data[self.infarct_model['variable']] +=\
                                i.data['infarct_increment']

                            #print self.hs_objs_list[r].myof.data[self.infarct.model['variable']]
                        
                        for b in self.border_zone_regions:
                            self.hs_objs_list[b].myof.data[self.infarct_model['variable']] +=\
                                i.data['boundary_zone_increment']

                    elif self.infarct_model['level'] == 'membranes':
                        for r in self.infarct_regions:
                            self.hs_objs_list[r].memb.data[self.infarct_model['variable']] +=\
                                i.data['infarct_increment']
                        for b in self.border_zone_regions:
                            self.hs_objs_list[b].memb.data[self.infarct_model['variable']] +=\
                                i.data['boundary_zone_increment']
                            


                    '''elif self.infarct_model['level'] == 'chronic':
                        for r in self.infarct_regions:
                            self.hs_objs_list[r].memb.data[self.infarct_model['variable']] +=\
                                i.data['infarct_increment']
                            

                            dolfin_functions["passive_params"][k][-1].vector()[jj] = base_value*scaling_factor
                            dolfin_functions["passive_params"]["bt"][-1].vector()[jj] = 8
                            dolfin_functions["passive_params"]["bf"][-1].vector()[jj] = 10
                            dolfin_functions["passive_params"]["bfs"][-1].vector()[jj] = 10
                            dolfin_functions["cb_number_density"][-1].vector()[jj] = 0
                            
                        for b in self.border_zone_regions:
                            self.hs_objs_list[b].memb.data[self.infarct_model['variable']] +=\
                                i.data['boundary_zone_increment']'''
        
        # Rubild system arrays
        self.rebuild_from_perturbations()
        # Proceed time
        (activation, new_beat,self.end_diastolic) = \
            self.hr.implement_time_step(time_step)

        if self.comm.Get_rank() == 0:
            # Solve MyoSim ODEs across the mesh
            print 'Solving MyoSim ODEs across the mesh'
        start = time.time()

        
        for j in range(self.local_n_of_int_points):
            
            #for p in ['k_1','k_3','k_on'] :
                ##MM note: below is overriding het stuff
            for p in ['k_1','k_3','k_on','cb_number_density'] :
                self.mesh.data[p][j] = self.hs_objs_list[j].myof.data[p]
                   
            for p in ['k_act','k_serca']:
                self.mesh.data[p][j] = self.hs_objs_list[j].memb.data[p]

            self.hs_objs_list[j].update_simulation(time_step, 
                                                self.delta_hs_length_list[j], 
                                                activation,
                                                self.cb_stress_list[j],
                                                self.pass_stress_list[j])
            self.hs_objs_list[j].update_data()
            
            if j%1000==0 and self.comm.Get_rank() == 0:
                print '%.0f%% of integer points are updated' % (100*j/self.local_n_of_int_points)
            self.y_vec[j*self.y_vec_length+np.arange(self.y_vec_length)]= \
                self.hs_objs_list[j].myof.y[:]
            


        end =time.time()
        
    

        for p in ['k_1','k_3','k_on','cb_number_density','k_act','k_serca'] :
            self.mesh.model['functions'][p].vector()[:] = \
                  self.mesh.data[p]
                
        if self.comm.Get_rank() == 0:
            print 'Required time for solving myosim was'
            t = end-start 
            print t

        # Now update fenics FE for population array (y_vec) and hs_length
        self.mesh.model['functions']['y_vec'].vector()[:] = self.y_vec
        self.mesh.model['functions']['hsl_old'].vector()[:] = self.hs_length_list


        # Update LV cavity volume fenics function        
        self.mesh.model['functions']['LVCavityvol'].vol = \
            self.circ.data['v'][-1]

        self.comm.Barrier()
        #Solve cardiac mechanics weak form
        #--------------------------------
        if self.comm.Get_rank() == 0:
            print 'solving weak form'
        self.solver.solvenonlinear()
        

        # Start updating variables after solving the weak form 
        # First pressure in circulation
        for i in range(self.circ.model['no_of_compartments']-1):
            self.circ.data['p'][i] = (self.circ.data['v'][i] - self.circ.data['s'][i]) / \
                    self.circ.data['compliance'][i]
        # 0.0075 is for converting to mm Hg
        self.circ.data['p'][-1] = \
                0.0075*self.mesh.model['uflforms'].LVcavitypressure()

        # Advance the coronary tree.  This must stay AFTER solvenonlinear()
        # and after the compartment pressures are recomputed above: it reads
        # the stress state and the aortic pressure, and both are one timestep
        # stale anywhere earlier in this method.
        #
        # Use p[0], not pressure_aorta: p[] is recomputed in the loop just
        # above, whereas pressure_aorta is only refreshed by updata_data()
        # much later in the timestep, so it lags by one step (~2 mmHg).
        if (self.perf):
            self.perf.implement_time_step(
                self.circ.data['p'][0],
                time_step,
                self.data['time'],
                mesh_model=self.mesh.model)
        # Then update FE function for cross-bridge stress, hs_length, and passive stress
        # across the mesh
        self.cb_stress_list = project(self.mesh.model['functions']['cb_stress'],
                                self.mesh.model['function_spaces']['quadrature_space']).vector().get_local()[:]

        self.mesh.model['functions']['hsl_old'].vector()[:] = \
            project(self.mesh.model['functions']['hsl'], 
            self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

        new_hs_length_list = \
            project(self.mesh.model['functions']['hsl'], 
            self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

        self.delta_hs_length_list = new_hs_length_list - self.hs_length_list
        self.hs_length_list = new_hs_length_list
        
        #self.mesh.model['functions']['myofiber_stretch'].vector()[self.mesh.model['functions']['myofiber_stretch'].vector()<1.0]=1.0

        temp_DG = project(self.mesh.model['functions']['Sff'], 
                    FunctionSpace(self.mesh.model['mesh'], "DG", 1), 
                    form_compiler_parameters={"representation":"uflacs"})

        p_f = interpolate(temp_DG, self.mesh.model['function_spaces']["quadrature_space"])
        self.pass_stress_list = p_f.vector().get_local()[:]
        
        # Convert negative passive stress in half-sarcomeres to 0
        self.pass_stress_list[self.pass_stress_list<0] = 0

        self.comm.Barrier()
        # Update sim data for non-spatial variables on root core (i.e. 0)
        """###############"""
        # check Sff
        if self.comm.Get_rank() == 0:
            print 'Checking Sff values'
        Sff = project(self.mesh.model['functions']['Sff'], 
                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

        inner_p = inner(self.mesh.model['functions']['f0'],
                        self.mesh.model['functions']['total_stress']*\
                            self.mesh.model['functions']['f0'])

        #total_stress = project(inner_p,self.mesh.model['function_spaces']['growth_scalar_FS'],
        #                    form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]   
        
        neg_sff = np.array(Sff[Sff<0])
        num_of_neg_sff = len(neg_sff)
        self.data['Sff'] = Sff
        print 'Core: %d, num of points with negative Sff:%d' %(self.comm.Get_rank(),num_of_neg_sff)

        #self.data['total_stress_spatial'] = total_stress
        self.sff_tracker.append(Sff)
        """###############"""
        """###############"""
        if self.end_diastolic:
            self.data['sff_mean'] = np.mean(self.sff_tracker,axis=0)
            neg_ind_local = np.where(self.data['sff_mean']<0)[0]
            neg_ind_global = self.dofmap[neg_ind_local]
            z_neg_sff = self.z_coord[neg_ind_global]
            #print 'z_neg_sff'
            #print z_neg_sff
            self.sff_tracker = []

        # check myofiber stretch
        #alpha_f = project(self.mesh.model['functions']['alpha_f'], 
        #            FunctionSpace(self.mesh.model['mesh'], "DG", 1), 
        #            form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
        myo_stretch = project(self.mesh.model['functions']['myofiber_stretch'], 
                    self.mesh.model['function_spaces']['quadrature_space']).vector().get_local()[:]
        #self.data['hsl0'] = hsl0
        self.data['hsl'] = new_hs_length_list
        self.data['alpha_f'] = myo_stretch
        """if self.comm.Get_rank() == 0:
            print 'Checking myofiber stretch'
            print 'hsl:'
            print new_hs_length_list

            print 'myo_stretch:'
            print myo_stretch 
            print 'Sff:'
            print Sff """
        """###############"""
        if self.gr:            
            #self.data['growth_active'] = 0
            for g in self.prot.growth_activations:
                # Initilize indicies for growth
                # 'gr_start_active': identify the first cycle after growth is activated
                # 'gr_active': identify the activation of growth onward
                # initial_gr_cycle_counter: counter for initial growth step
                if self.t_counter == g.data['t_start_ind']:
                    self.gr.data['gr_start_active'] = 1
                    self.gr.data['gr_active'] = 0
                    self.gr.initial_gr_cycle_counter = 1

                # identify if we are not in the initial growth steps anymore
                if self.gr.initial_gr_cycle_counter > self.gr.initial_gr_cycles:
                    self.gr.data['gr_start_active'] = 0

                # Implement growth when is
                if ((self.t_counter >= g.data['t_start_ind']) and
                        (self.t_counter < g.data['t_stop_ind'])):
                    
                    if self.comm.Get_rank() == 0:
                        print 'Growth module is activated'
                    
                    # identify the cycle before happening of growth cycles for 
                    # calculating setpoint
                    self.gr.data['gr_setpoint_active'] = 0
                    if self.gr.initial_gr_cycle_counter == self.gr.initial_gr_cycles - 1:
                        self.gr.data['gr_setpoint_active'] = 1
                        self.gr.store_setpoint(self.gr.data['gr_setpoint_active'])
                        
                        # assign setpoint when it is at end diastole 
                        if self.end_diastolic:
                            self.gr.assign_setpoint()
                            self.gr.data['gr_active'] = 1
                    else: 
                         self.gr.data['gr_setpoint_active'] = 0

                    # calculate stimulus at the last cycle before hapening of growth
                    self.gr.data['gr_stimulus_active'] = 0
                    if self.gr.initial_gr_cycle_counter >= (self.gr.initial_gr_cycles - 1) and \
                        self.gr.growth_frequency_n_counter == self.gr.growth_frequency_n:
                        #print 'True for theta'
                        self.gr.data['gr_stimulus_active'] = 1

                    # implement growth, it will handle storing data and tracking the changes
                    # updating dolfin functions like 'local_thetas' and 'global_thetas'
                    self.gr.implement_growth(self.end_diastolic,time_step)
                    
                    # let's grow the geometry when thetas are calculated and time-step is
                    # at end-diastole
                    if self.end_diastolic:

                        if self.gr.growth_frequency_n_counter == self.gr.growth_frequency_n and\
                             self.gr.initial_gr_cycle_counter >= self.gr.initial_gr_cycles:

                            #print 'True for growth' 
                            # store cavity volume before growth to reload back to this vol
                            ED_vol = self.mesh.model['uflforms'].LVcavityvol()
                            if self.comm.Get_rank() == 0:
                                print 'Reference volume before growth'
                                print self.reference_LV_vol
                         

                            # update dolfin functions for thetas that Fg is defined upon
                            # Fg = theta_f(f0xf0) + theta_s(s0xs0) + theta_n(n0xn0)
                            for dir in ['fiber','sheet','sheet_normal']:
                                name = 'theta_' + dir
                                temp_name = 'temp_' + name
                                local_theta = self.gr.mechan.model['functions'][temp_name].vector().get_local()[:]
                                self.gr.mechan.model['functions'][name].vector()[:] = local_theta
                                   
                                    #self.gr.mechan.model['functions'][temp_name].vector().get_local()[:]
                                #print self.gr.mechan.model['functions'][temp_name].vector().get_local()[:]
                            """########start#######"""
                            Fg = self.gr.mechan.model['functions']['Fg']
                            Fe = self.gr.mechan.model['functions']['Fe']

                            temp_Fg = project(Fg,self.gr.mechan.model['function_spaces']['tensor_space'],
                                                form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
                            temp_Fe = project(Fe,self.gr.mechan.model['function_spaces']['tensor_space'],
                                                form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
                            F = self.gr.mechan.model['functions']['Fmat']
                            temp_F = project(F,self.gr.mechan.model['function_spaces']['tensor_space'],
                                                form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
                            #print Fg
                            if self.comm.Get_rank() == 0:
                                print 'Fg after updating Fg'
                                print temp_Fg
                                print 'Fe after updating Fg'
                                print temp_Fe
                                print 'F after updating Fg'
                                print temp_F
                            """============================== """
                            #do stuff for printing Fg and Fe
                            min_Fg = temp_Fg.min()
                            max_Fg = temp_Fg.max()
                            min_Fe = temp_Fe.min()
                            max_Fe = temp_Fe.max()
                            if self.comm.Get_rank() != 0:
                                self.comm.send(min_Fg,dest = 0,tag = 10)
                                self.comm.send(max_Fg,dest = 0,tag = 11)
                                self.comm.send(min_Fe,dest = 0,tag = 12)
                                self.comm.send(max_Fe,dest = 0,tag = 13)

                            if self.comm.Get_rank() == 0:
                                min_Fg_array = [temp_Fg.min()]
                                max_Fg_array = [temp_Fg.max()]
                                min_Fe_array = [temp_Fe.min()]
                                max_Fe_array = [temp_Fe.max()]

                                for i in range(1,self.comm.Get_size()):
                                        min_Fg_array.append(self.comm.recv(source = i, tag = 10))
                                        max_Fg_array.append(self.comm.recv(source = i, tag = 11))
                                        min_Fe_array.append(self.comm.recv(source = i, tag = 12))
                                        max_Fe_array.append(self.comm.recv(source = i, tag = 13))
                            
                            if self.comm.Get_rank() == 0:
                                print 'min of Fg'
                                print np.array(min_Fg_array).min()
                                print 'max of Fg'
                                print np.array(max_Fg_array).max()
                                print 'min of Fe'
                                print np.array(min_Fe_array).min()
                                print 'max of Fe'
                                print np.array(max_Fe_array).max()

                            #do stuff for printing theta
                            for n,comp in enumerate(self.gr.components):
                                theta_name = 'gr_local_theta' + '_' +  comp.data['type']
                                min_theta = self.gr.data[theta_name].min()
                                max_theta = self.gr.data[theta_name].max()
                                j= 14 + n
                                if self.comm.Get_rank() != 0:
                                    self.comm.send(min_theta,dest = 0,tag = j+1)
                                    self.comm.send(max_theta,dest = 0,tag = j+2)
                                if self.comm.Get_rank() == 0:
                                    min_theta_array = [self.gr.data[theta_name].min()]
                                    max_theta_array = [self.gr.data[theta_name].max()]
                                    for i in range(1,self.comm.Get_size()):
                                        min_theta_array.append(self.comm.recv(source = i, tag = j+1))
                                        max_theta_array.append(self.comm.recv(source = i, tag = j+2))
                                
                                rank_of_min = 0
                                rank_of_max = 0
                                if self.comm.Get_rank() == 0:
                                    rank_of_min = np.argmin(min_theta_array)
                                    rank_of_max = np.argmax(max_theta_array)
                                rank_of_min = self.comm.bcast(rank_of_min,root=0)
                                rank_of_max = self.comm.bcast(rank_of_max,root=0)

                                if self.comm.Get_rank() == rank_of_min:
                                    index = np.argmin(self.gr.data[theta_name])
                                    report_dict = dict()
                                    report_dict['Type'] = 'Min Theta'
                                    report_dict['direction'] = comp.data['type']
                                    report_dict['Rank'] = self.comm.Get_rank()
                                    report_dict['int_point'] = index
                                    report_dict['deviation'] = self.gr.data['gr_deviation_' + comp.data['type']][index]
                                    report_dict['global_theta'] = self.gr.data['gr_global_theta_' + comp.data['type']][index]
                                    report_dict['local_theta'] = self.gr.data['gr_local_theta_' +  comp.data['type']][index]
                                    report_dict['stimulus'] = self.gr.data['gr_stimulus_'+comp.data['type']][index]
                                    report_dict['setpoint'] = self.gr.data['gr_setpoint_'+comp.data['type']][index]
                                    dofmap = self.dofmap[index]
                                    #report_dict['dofmap'] = dofmap
                                    report_dict['x_ccord'] = self.x_coord[dofmap]
                                    report_dict['y_ccord'] = self.y_coord[dofmap]
                                    report_dict['z_ccord'] = self.z_coord[dofmap]

                                    print(json.dumps(report_dict, indent=4))
                                    
                                if self.comm.Get_rank() == rank_of_max:
                                    index = np.argmin(self.gr.data[theta_name])
                                    report_dict = dict()
                                    report_dict['Type'] = 'Max Theta'
                                    report_dict['direction'] = comp.data['type']
                                    report_dict['Rank'] = self.comm.Get_rank()
                                    report_dict['int_point'] = index
                                    report_dict['deviation'] = self.gr.data['gr_deviation_' + comp.data['type']][index]
                                    report_dict['global_theta'] = self.gr.data['gr_global_theta_' + comp.data['type']][index]
                                    report_dict['local_theta'] = self.gr.data['gr_local_theta_' +  comp.data['type']][index]
                                    report_dict['stimulus'] = self.gr.data['gr_stimulus_'+comp.data['type']][index]
                                    report_dict['setpoint'] = self.gr.data['gr_setpoint_'+comp.data['type']][index]
                                    dofmap = self.dofmap[index]
                                    #report_dict['dofmap'] = dofmap
                                    report_dict['x_ccord'] = self.x_coord[dofmap]
                                    report_dict['y_ccord'] = self.y_coord[dofmap]
                                    report_dict['z_ccord'] = self.z_coord[dofmap]
                                    
                                    print(json.dumps(report_dict, indent=4))

                                n_of_min_theta = len(self.gr.data[theta_name][self.gr.data[theta_name]<0.5])
                                n_of_max_theta = len(self.gr.data[theta_name][self.gr.data[theta_name]>1.5])
                                if self.comm.Get_rank() != 0:
                                    self.comm.send(n_of_min_theta,dest = 0,tag = j+3)
                                    self.comm.send(n_of_max_theta,dest = 0,tag = j+4)
                                if self.comm.Get_rank() == 0:
                                    n_min_theta_array = [n_of_min_theta]
                                    n_max_theta_array = [n_of_max_theta]
                                    for i in range(1,self.comm.Get_size()):
                                        n_min_theta_array.append(self.comm.recv(source = i, tag = j+3))
                                        n_max_theta_array.append(self.comm.recv(source = i, tag = j+4))
                                    print 'n_min_theta_array'
                                    print n_min_theta_array
                                    print 'n_max_theta_array'
                                    print n_max_theta_array

                                n_total_min_theta = self.comm.reduce(n_of_min_theta)
                                n_total_max_theta = self.comm.reduce(n_of_max_theta)

                                n_total_min_theta = self.comm.bcast(n_total_min_theta)
                                n_total_max_theta = self.comm.bcast(n_total_max_theta)
                                if self.comm.Get_rank() == 0:
                                    print 'n_total_min_theta'
                                    print n_total_min_theta
                                    print 'n_total_max_theta'
                                    print n_total_max_theta
                                
                                
                            """============================== """
                            """#######end########"""
                            # Grow reference configuration
                            self.gr.grow_reference_config()

                            # reset Fg = 1
                            for dir in ['fiber','sheet','sheet_normal']:
                                name = 'theta_' + dir
                                self.gr.mechan.model['functions'][name].vector()[:] = 1
                            #self.update_theta_Fg()

                            # reinitialize mesh onjects everywhere
                            if self.comm.Get_rank() == 0:
                                print 'Updating Mesh class'

                            # store information for updating the reference geometry
                            predefined_functions = dict()
                            predefined_functions['facetboundaries'] = self.gr.mechan.model['functions']['facetboundaries']
                            predefined_functions['hsl0'] = self.gr.mechan.model['functions']['hsl0']
                            predefined_functions['f0'] = self.gr.mechan.model['functions']['f0']
                            predefined_functions['s0'] = self.gr.mechan.model['functions']['s0']
                            predefined_functions['n0'] = self.gr.mechan.model['functions']['n0']
                            
                            #reinitialize mesh class with the geometry from growth
                            self.mesh = MeshClass(self,predefined_mesh = self.gr.mechan.model['mesh'],
                                                    predefined_functions = predefined_functions)
                            #reinitialize growth mechanics class with the geometry from growth
                            self.gr.reinitialize_mesh_object_for_growth(predefined_functions)

                            # reinitialize solver object
                            self.solver =  NSolver(self,self.mesh,self.comm)

                            # reinitialize dof mapping
                            self.initialize_dof_mapping()
                            # reinitialize integer points
                            self.initialize_integer_points()

                            rank_id = self.comm.Get_rank()
                            print '%0.0f integer points have been assigned to core %0.0f'\
                                %(self.local_n_of_int_points,rank_id)
                            # update coordinates of nodes over updated reference geometry
                            self.handle_coordinates_of_geometry()
                            # adjust apex contractility if needed 
                            self.handle_apex_contractility(self.instruction_data)
                            # handle half-sarocomere visualization
                            self.handle_hs_visualization_on_mesh()
                            # update mesh in circulatory object 
                            self.circ.mesh = self.mesh
                        # check if the pressure is zero 
                            
                            # reset solution to zero 
                            self.mesh.model['functions']['w'].vector()[:] = 0.0
                            """#######start########"""
                            sol = self.mesh.model['functions']['w'].vector().array()[:] 
                            sol_gr = self.gr.mechan.model['functions']['w'].vector().array()[:] 
                            if self.comm.Get_rank() == 0:
                                print 'Checking solution in mesh class is reset to 0'
                                print sol
                                print 'Checking solution in gr class is reset to 0'
                                print sol_gr
                            """#######end########"""

                            # now save mesh file for reference geometry 
                            file_path = os.path.join(self.growth_path,'growth_' + str(self.data['time']) +'.xdmf') 
                            self.growth_mesh = XDMFFile(mpi_comm_world(),file_path)
                            self.growth_mesh.parameters.update({"functions_share_mesh": True,
                                                        "rewrite_function_mesh": True})
                            self.growth_mesh.write(self.mesh.model['mesh'])
                            
                            
                            """#######start########"""
                            Fg = self.gr.mechan.model['functions']['Fg']
                    
                            Fe = self.gr.mechan.model['functions']['Fe']
                                            #Fg = self.mesh.model['functions']['Fg']
                            temp_Fg = project(Fg,self.gr.mechan.model['function_spaces']['tensor_space'],
                                                form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
                            temp_Fe = project(Fe,self.gr.mechan.model['function_spaces']['tensor_space'],
                                                form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
                            F = self.gr.mechan.model['functions']['Fmat']
                            temp_F = project(F,self.gr.mechan.model['function_spaces']['tensor_space'],
                                            form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
                            #E = self.mesh.model['functions']['E']
                            #temp_E = project(E,self.mesh.model['function_spaces']['tensor_space'],
                            #                form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
                            if self.comm.Get_rank() == 0:
                                print 'Fg after reseting w'
                                print temp_Fg
                                print 'Fe after reseting w'
                                print temp_Fe
                                print 'F after reseting w'
                                print temp_F

                            """#######end########"""

                            # now reload back to ED vol
                            self.reference_LV_vol = \
                                self.mesh.model['uflforms'].LVcavityvol()
                            
                            self.mesh.model['functions']['LVCavityvol'].vol = \
                                self.mesh.model['uflforms'].LVcavityvol()
                            """#######start########"""
                            lv_vol = self.mesh.model['uflforms'].LVcavityvol()
                            #lv_p = 0.0075*self.mesh.model['uflforms'].LVcavitypressure()
                            expression_vol = self.mesh.model['functions']['LVCavityvol'].vol 
                            
                            if self.comm.Get_rank() == 0: 
                                print 'lv vol right before solve nonlinear'
                                print lv_vol
                                print "expression vol right before solve nonlinear "
                                print expression_vol
                                #print'lv press'
                                #print lv_p
                            #self.solver.solvenonlinear()

                            lv_vol = self.mesh.model['uflforms'].LVcavityvol()
                            lv_p = 0.0075*self.mesh.model['uflforms'].LVcavitypressure()
                            expression_vol = self.mesh.model['functions']['LVCavityvol'].vol 
                            
                            if self.comm.Get_rank() == 0: 
                                print 'lv vol'
                                print lv_vol
                                print "expression vol "
                                print expression_vol
                                print'lv press'
                                print lv_p
                            """#######end########"""
                            # redefine hs attributes 
                            # Start with half-saromere length
                            self.hs_length_list = self.mesh.hs_length_list
                            # Delta half-sarcomere length
                            self.delta_hs_length_list = np.zeros(self.local_n_of_int_points)
                            # Active stress generated by cross-bridge cycling of myosin
                            self.cb_stress_list = self.mesh.cb_stress_list
                            # Passive stress in half-sarcomeres
                            self.pass_stress_list = self.mesh.pass_stress_list

                            """ Generating half-sarcomere object list"""
                            for i in np.arange(self.local_n_of_int_points):
                                #""" Assign the hs length according to what used in the mesh"""
                                self.hs_objs_list[i].data['hs_length'] = \
                                    self.hs_length_list[i]
                                self.hs_objs_list[i].myof.y = \
                                    self.hs.myof.y
                                
                            """#######start########"""
                            y_vec = self.mesh.model['functions']['y_vec'].vector().array()[:]
                            if self.comm.Get_rank() == 0:
                                print 'y_vec in hs obj'
                                print self.hs_objs_list[0].myof.y
                                print 'y_vec in hs class' 
                                print self.hs.myof.y
                                
                            if self.comm.Get_rank() == 0:
                                print 'y_vec in meshclass'
                                print y_vec
                            """#######end########"""

                            # now reload back to ED vol in 10 steps
                            n_step = 10.0
                            loading_vol = ED_vol - self.reference_LV_vol
                            delta_vol = loading_vol / n_step
                            activation = 0
                            if self.comm.Get_rank() == 0:
                                print 'Diastolic loading/unloading ...'
                                #print 'Seting the LV cavity vol expression to be real current LV vol'
                            
                            #self.solver.solvenonlinear()
                            for n in range(int(n_step)):
                                expres_vol = self.mesh.model['functions']['LVCavityvol'].vol
                                if self.comm.Get_rank() == 0:
                                    print 'Inc vol: %f'%delta_vol
                                    print expres_vol

                                # solve hs to update y_vec while we are loading back to ED
                                for j in range(self.local_n_of_int_points):
                                    self.hs_objs_list[j].update_simulation(time_step,
                                                                            self.delta_hs_length_list[j], 
                                                                            activation,
                                                                            self.cb_stress_list[j],
                                                                            self.pass_stress_list[j])
                                    """if self.comm.Get_rank() == 0:
                                        print 'y_vec from hs obj class while reloading'
                                        print self.hs_objs_list[j].myof.y"""
                                    self.y_vec[j*self.y_vec_length+np.arange(self.y_vec_length)]= \
                                        self.hs_objs_list[j].myof.y[:]
                                    if j%1000==0 and self.comm.Get_rank() == 0:
                                        print '%.0f%% of integer points are updated' % (100*j/self.local_n_of_int_points)

                                self.mesh.model['functions']['y_vec'].vector()[:] = self.y_vec
                                y_vec = self.mesh.model['functions']['y_vec'].vector().array()[:]
                                if self.comm.Get_rank() == 0:
                                    print 'y_vec while reloading'
                                    print y_vec
                                self.mesh.model['functions']['hsl_old'].vector()[:] = self.hs_length_list

                                # Fill the LV with more blood
                                self.mesh.model['functions']['LVCavityvol'].vol += delta_vol
                                #lv_vol = self.mesh.model['functions']['LVCavityvol'].vol
                                lv_vol = self.mesh.model['uflforms'].LVcavityvol()
                                if self.comm.Get_rank() == 0:
                                    print 'Lv vol before solving %f' %lv_vol
                                
                                self.comm.Barrier()
                                self.solver.solvenonlinear()
                                lv_vol = self.mesh.model['uflforms'].LVcavityvol()
                                #remained_steps = n_step - (n+1)
                                if self.comm.Get_rank() == 0:
                                    print 'LV vol at step %d of loading/unloading is: %f' %(n,lv_vol)
                                
                                # update 
                                self.cb_stress_list = project(self.mesh.model['functions']['cb_stress'],
                                    self.mesh.model['function_spaces']['quadrature_space']).vector().get_local()[:]

                                self.mesh.model['functions']['hsl_old'].vector()[:] = \
                                    project(self.mesh.model['functions']['hsl'], 
                                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

                                new_hs_length_list = \
                                    project(self.mesh.model['functions']['hsl'], 
                                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

                                self.delta_hs_length_list = new_hs_length_list - self.hs_length_list
                                if self.comm.Get_rank() == 0:
                                    print 'delta hsl' 
                                    print self.delta_hs_length_list
                                self.hs_length_list = new_hs_length_list
                                
                                temp_DG = project(self.mesh.model['functions']['Sff'], 
                                            FunctionSpace(self.mesh.model['mesh'], "DG", 1), 
                                            form_compiler_parameters={"representation":"uflacs"})

                                p_f = interpolate(temp_DG, self.mesh.model['function_spaces']["quadrature_space"])
                                self.pass_stress_list = p_f.vector().get_local()[:]
                                
                                # Convert negative passive stress in half-sarcomeres to 0
                                self.pass_stress_list[self.pass_stress_list<0] = 0
                            
                                self.comm.Barrier()

                            """#######start########"""
                            #self.diastolic_loading(loading_vol)
                        
                            # reset y_vec back to its original value before growth

                            # solve with updted y_vec
                            hs_l = project(self.mesh.model['functions']['hsl'], 
                                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]
                            if self.comm.Get_rank() == 0:
                                print 'hsl after reloading'
                                print hs_l
                            #print 'solving weak form after reseting y_vec back to its original values'
                            #self.solver.solvenonlinear()
                            y_vec = self.mesh.model['functions']['y_vec'].vector().array()[:]
                            if self.comm.Get_rank() == 0:
                                print 'y_vec after reloading'
                                print y_vec
                            
                            lv_p = 0.0075*self.mesh.model['uflforms'].LVcavitypressure()
                            
                            if self.comm.Get_rank() == 0: 
                                print'lv press after reload back to ED'
                                print lv_p
                            # save LV geometry at ED 
                            file_path_ED = os.path.join(self.growth_path,'growth_ED' + str(self.data['time']) +'.xdmf') 
                            growth_mesh_ED = XDMFFile(mpi_comm_world(),file_path_ED)
                            growth_mesh_ED.parameters.update({"functions_share_mesh": True,
                                                        "rewrite_function_mesh": True})
                            growth_mesh_ED.write(self.mesh.model['mesh'])
                            """#######end########"""
                            # update the LV pressure in circultaion with new mesh 
                            self.circ.data['p'][-1] = \
                                0.0075*self.mesh.model['uflforms'].LVcavitypressure()
                        
                            self.gr.growth_frequency_n_counter = 0
                        
                        else:
                            self.gr.growth_frequency_n_counter += 1
                        
                        self.gr.initial_gr_cycle_counter += 1


#############  FR class
  # Check for fiber reorientation and implement  (data addressing should be checked)
        if (self.fr):
            self.data['fr_active'] = 0
            for f in self.prot.fiber_re_activations:

                if ((self.t_counter >= f.data['t_start_ind']) and
                        (self.t_counter < f.data['t_stop_ind'])):
                    self.data['fr_active'] = 1
                    if self.comm.Get_rank() == 0:
                        print("fiber reorientation active")


                '''if ((self.t_counter >= f.data['t_start_ind1']) and
                        (self.t_counter < f.data['t_stop_ind1'])):
                    self.data['fr_active'] = 1
                    if self.comm.Get_rank() == 0:
                        print("fiber reorientation active1")


                if ((self.t_counter >= f.data['t_start_ind2']) and
                        (self.t_counter < f.data['t_stop_ind2'])):
                    self.data['fr_active'] = 1
                    if self.comm.Get_rank() == 0:
                        print("fiber reorientation active2")'''




            if self.data['fr_active'] == 1:

                if self.comm.Get_rank() == 0:
                    print "updating fiber orientation"
                #deg = 2
                #VQuadelem = VectorElement("Quadrature", self.mesh.ufl_cell(), degree=deg, quad_scheme="default")
                #VQuadelem._quad_scheme = 'default'
                #fiberFS = FunctionSpace(self.mesh, VQuadelem)
    

                #PK2_passive = self.mesh.model['functions']['total_passive_PK2']
                #Pactive = self.mesh.model['functions']['Pactive']
                #total_stress = PK2_passive + Pactive
                #kappa = self.fr.data['time_constant']


          
                fdiff = self.fr.stress_law(self.fr.data['signal'],time_step,self.mesh.model['function_spaces']['fiber_FS'])
                
                temp_fiber = self.mesh.model['functions']['f0'].vector().get_local()[:]
                
            

                local_fdiff = fdiff.vector().get_local()[:]

                
                gdim2 = self.mesh.model['mesh'].geometry().dim()
                self.lcoord = self.mesh.model['function_spaces']['quadrature_space'].\
                tabulate_dof_coordinates().reshape((-1, gdim2))
                ### Below not active now. since stress might not be realisic in base, we can exclude some basal points from fiber reoriantaion
                #print('point n', np.shape(self.lcoord[:,2]))  
                
                
                cnt =0 
                cnt2 =0 
                l1 = -0.02
                l2 = -0.1

                
                
                for i in np.arange(self.local_n_of_int_points):
                    if self.lcoord[i][2]< l2:  # normal FR
                        # wrong way: temp_fiber[i] += local_fdiff[i]
                        temp_fiber[i*3:i*3+3]+= local_fdiff[i*3:i*3+3]
                        cnt = cnt +1
                    
                    if self.lcoord[i][2]< l1 and self.lcoord[i][2]> l2:  # transition region
                        # wrong way: temp_fiber[i] += local_fdiff[i]

                        coef = (l1-self.lcoord[i][2])/(l1-l2)
                        temp_fiber[i*3:i*3+3]+= local_fdiff[i*3:i*3+3] * coef * coef 
                        cnt2 = cnt2 +1
                #print ("cnt",cnt)  
                #print ("cnt2",cnt2)  
                        
                

                ### all point FR
                #temp_fiber += fdiff.vector().get_local()[:]
                self.mesh.model['functions']['f0'].vector()[:] = temp_fiber 

                

                s1 , n1 ,f1= self.fr.update_local_coordinate_system(self.mesh.model['functions']['f0'])
                
                self.mesh.model['functions']['s0'].vector()[:]=s1   ### on the left hand side get local is not needed as it can find the right place of the data in global function
                self.mesh.model['functions']['n0'].vector()[:]=n1
                self.mesh.model['functions']['f0'].vector()[:]=f1   ### f0  is being renormalized here after reorientation

                ##MM below parameters are calculated for post processing purposes
                #self.mesh.model['functions']["fdiff_mag"] = (sqrt((inner(fdiff,fdiff))))
                l_f0 = self.mesh.model['functions']['f0'].vector().get_local()[:] 
                ## important note: if we localize fiber data here as initial fiber it does not contain inital fiber as it is also updated automatically. initial fiber sould be localized out of time loop
                
                l_fdiff_ang = self.mesh.model['functions']["fdiff_ang"].vector().get_local()[:] 

                
                for ii in np.arange(self.local_n_of_int_points):
                    
                    l_f0_holder = l_f0[ii*3:ii*3+3]
                    l_f00_holder = self.l_f00[ii*3:ii*3+3]
                    
                    cos = (np.inner(l_f0_holder,l_f00_holder))/(sqrt(np.inner(l_f0_holder,l_f0_holder))*sqrt(np.inner(l_f00_holder,l_f00_holder)))
                    cos = np.clip(cos, -1, 1)  #MM here avoids values abouve 1 cause nan results
                    rad = np.arccos(cos) 
                    theta = math.degrees(rad)
                    l_fdiff_ang[ii] = theta
                    
                
                self.mesh.model['functions']["fdiff_ang"].vector()[:] = l_fdiff_ang
                

                if self.comm.Get_rank() == 0:

                    print "CHECKING NUMBER OF FIBER VECTORS"
                    print np.shape(self.mesh.model['functions']['f0'].vector().get_local())
                    print "Fiber orientation updated"
                
                
       


                ##MM to save the fiber even before fiber remodleing this apart needs to be out of if FR = 1
                #f0_vs_time_array = np.zeros((self.global_n_of_int_points,3,self.prot.data['no_of_time_steps']))
            
        #MM in old code here f0 is being projected on fiber_FS. question: why is this needed as f0 is already on the fiber FS space
        #f0_vs_time_temp = project(self.mesh.model['functions']['f0'],self.mesh.model['function_spaces']['fiber_FS']).vector().get_local()[:]
             
#### below is one way of saving fiber data, which for now is not needed as we are saving fiber data in excell files as other params

        '''f0_vs_time_temp = self.mesh.model['functions']['f0'].vector().get_local()[:]
        f0_vs_time_temp2_global = self.comm.gather(f0_vs_time_temp)                    
        if self.comm.Get_rank() == 0:
            f0_vs_time_temp2_global = np.concatenate(f0_vs_time_temp2_global).ravel()
            f0_vs_time_temp2_global = np.reshape(f0_vs_time_temp2_global,(self.global_n_of_int_points,3))
            self.f0_vs_time_array[:,:,self.t_counter] = f0_vs_time_temp2_global
            print "SAVING F0 VS TIME ARRAY"
            np.save(self.instruction_data["output_handler"]['mesh_output_path'][0]+"/f0_vs_time.npy",self.f0_vs_time_array)'''

###################################

        

        ###MM below if is just for checking progression of F tensor
        if (self.comm.Get_rank() == 0):
            print ("time",self.data['time'])  
        #if self.data['time'] == 0.970 + (cnt*0.937) :

        EPSILON = 1e-6
        # Calculate the expected time
        #diastole_time = 0.002 + (self.cnt * 0.01)
        #systole_time = 0.004 + (self.cnt * 0.01)

        diastole_time = 0.970 + (self.cnt * 0.937)
        systole_time = 1.190 + (self.cnt * 0.937)

        Ell = Function(self.mesh.model['function_spaces']['quadrature_space'])
        Ecc = Function(self.mesh.model['function_spaces']['quadrature_space'])
        Err = Function(self.mesh.model['function_spaces']['quadrature_space'])
        self.mesh.model['functions']["Ell"] = Ell
        self.mesh.model['functions']["Err"] = Ecc
        self.mesh.model['functions']["Ecc"] = Err
        # Check if the time is within the tolerance range
        if abs(self.data['time'] - diastole_time) < EPSILON:

            if (self.comm.Get_rank() == 0):
                print ('tdia', diastole_time, "picked as peak diastole" )
            V = TensorFunctionSpace(self.mesh.model['mesh'], "CG", 1)
            self.Fdia = Function(V)
            self.Fdia = (project(self.mesh.model['uflforms'].Fe(), V))
          
        #if self.data['time'] == 1.190 + (cnt*0.937) :
            
        if abs(self.data['time'] - systole_time) < EPSILON:
            if (self.comm.Get_rank() == 0):
                print ("cycle strain is being calculated")
                print ('tsys',  systole_time, "picked as peak systole")
        
            self.Fsys = self.mesh.model['uflforms'].Fe()
            # self.Fcycle = self.Fsys*(self.Fdia^-1)
            i, j, k = indices(3)
            self.Fcycle = as_tensor(self.Fsys[i,j]*inv(self.Fdia)[j,k], (i,k))
            #self.Fcycle = as_tensor(self.Fsys* inv(self.Fdia))
            #Fe = as_tensor(F[i,j]*inv(Fg)[j,k], (i,k))
            self.Fdia_inv = inv(self.Fdia)
            self.Fdia_sample = self.mesh.model['uflforms'].F_print(self.Fdia)
            self.Fsys_sample = self.mesh.model['uflforms'].F_print(self.Fsys)
            self.Fcyc_sample = self.mesh.model['uflforms'].F_print(self.Fcycle)
            self.Fdia_inv = self.mesh.model['uflforms'].F_print(self.Fdia_inv)


            u = self.mesh.model['functions']["u"]
            d = u.ufl_domain().geometric_dimension()
            I = Identity(d)
            i, j, k = indices(3)
            self.Ecycle = 0.5*(as_tensor(self.Fcycle[k,i]*self.Fcycle[k,j] - I[i,j], (i,j)))

            self.Ecycle = dolfin.variable(self.Ecycle)

            ell = self.mesh.model['functions']["ell"]
            err = self.mesh.model['functions']["err"]
            ecc = self.mesh.model['functions']["ecc"]

            self.mesh.model['functions']["Ell"] = ell[i]*self.Ecycle[i,j]*ell[j]
            self.mesh.model['functions']["Err"] = err[i]*self.Ecycle[i,j]*err[j]
            self.mesh.model['functions']["Ecc"] = ecc[i]*self.Ecycle[i,j]*ecc[j]




            self.cnt = self.cnt +1

        
        #if (self.comm.Get_rank() == 0) and (self.data['time'] == (0.003 + (cnt*0.004))):
            if (self.comm.Get_rank() == 0):

                print ('cnt', self.cnt )
                print "Fdia Element {}:".format(10)
                print(self.Fdia_sample)
                print "Fsys Element {}:".format(10)
                print(self.Fsys_sample)
                print "Fcyc Element {}:".format(10)
                print(self.Fcyc_sample)
                print "Finv Element {}:".format(10)
                print(self.Fdia_inv)

        if (self.comm.Get_rank() == 0):
                print ('cnt', self.cnt )








        self.update_data(time_step)
        # SARA: Pass the current controller event, not the lagged data['new_beat'].
        if self.optimized_output:
            self._record_buffered_output(new_beat)
        # SARA: Independent mesh stride; global/spatial CSV strides are separate.
        mesh_due = (self.t_counter % self.mesh_output_frequency == 0
                    if self.optimized_output else
                    self.t_counter % self.dumping_data_frequency == 0)
        if mesh_due:
            if not self.optimized_output:
                if self.comm.Get_rank() == 0:
                    print 'Dumping data ...'
                    self.write_complete_data_to_sim_data()
                self.write_complete_data_to_spatial_sim_data(self.comm.Get_rank())
                self.write_counter += 1

            FE_DG0 = FiniteElement("DG",self.mesh.model['mesh'].ufl_cell(),0)
            FS_DG0 = FunctionSpace(self.mesh.model['mesh'],FE_DG0)
            
            # save data on mesh
            if self.mesh_obj_to_save:

                if self.comm.Get_rank() == 0:
                    print 'Saving to 3d mesh'
                    
                for m in self.mesh_obj_to_save:
                    if m == 'displacement':
                        temp_obj = self.mesh.model['functions']['w'].sub(0)
                        

                    if m == 'hs_length':
                        
                        temp_obj = project(self.mesh.model['functions']['hsl'], 

                                                self.mesh.model['function_spaces']["scalar"])
                        
                    if m == 'imp_pressure':
                        temp_obj = project(
                            self.mesh.model['uflforms'].parameters["pressure_variable"],
                            self.mesh.model['function_spaces']["scalar"],
                            form_compiler_parameters={"representation":"uflacs"})


                    if m in ['k_1','k_3','k_on','k_act','k_serca','cb_number_density','fiber_strain','Ell','Err','Ecc']:
                            temp_obj = project(self.mesh.model['functions'][m], 
                                                self.mesh.model['function_spaces']["scalar"])
                            

                    if m in ['k_1_DG0']:
                            temp_obj = project(self.mesh.model['functions']["k_1"], 
                                                FS_DG0)
                    
                    if m in ['x_ps_DG0']:
                            temp_obj = project(self.mesh.model['functions']["x_ps"], 
                                                FS_DG0)
                            
                            
                    if m == 'cb_number_density_DG0':
                            temp_obj = project(self.mesh.model['functions']["cb_number_density"], 
                                                FS_DG0)

                    if m == 'cb_number_density':
                            temp_obj = project(self.mesh.model['functions']["cb_number_density"], 
                                                self.mesh.model['function_spaces']["scalar"])


                    if m == 'active_stress':
                        #inner_p = self.mesh.model['functions']['Pactive']
                        #temp_obj= project(inner_p,Vq,form_compiler_parameters={"representation":"uflacs"})
                        temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['Pactive']*
                                        self.mesh.model['functions']['f0']),self.mesh.model['function_spaces']["scalar"],
                                        form_compiler_parameters={"representation":"uflacs"})
                        
                    if m == 'active_stress_DG0':
                        temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['Pactive']*
                                        self.mesh.model['functions']['f0']),
                                        FS_DG0,form_compiler_parameters={"representation":"uflacs"})

                    if m == 'reorienting_angle':

                        #temp_obj = project(self.mesh.model['functions']['f0'],self.mesh.model['function_spaces']['fiber_FS'])  # should be checked: .vector().get_local()[:]   just added
                        finite_element_R0 = FiniteElement("DG",self.mesh.model['mesh'].ufl_cell(),0)
                        finite_elemet_R00 = FunctionSpace(self.mesh.model['mesh'],finite_element_R0)
                        temp_obj = project(self.mesh.model['functions']["fdiff_ang"],finite_elemet_R00)


                        
    
                    if m == 'c_param_DG0':



                        temp_obj = project(self.mesh.model['functions']['dolfin_functions']["passive_params"]["c"][-1],FS_DG0)
                        #File(self.instruction_data["output_handler"]['mesh_output_path'][0] + "c_param.pvd") << project(self.mesh.model['functions']['dolfin_functions']["passive_params"]["c"][-1],FunctionSpace(self.mesh.model['mesh'],"DG",0))

                    if m == 'c_param':


                        temp_obj = project(self.mesh.model['functions']['dolfin_functions']["passive_params"]["c"][-1],self.mesh.model['function_spaces']["scalar_CG"])
                        #File(self.instruction_data["output_handler"]['mesh_output_path'][0] + "c_param.pvd") << project(self.mesh.model['functions']['dolfin_functions']["passive_params"]["c"][-1],FunctionSpace(self.mesh.model['mesh'],"DG",0))

                    if m == 'bt_param_DG0':

                            temp_obj = project(self.mesh.model['solver_params']['bt'][-1],FS_DG0)

                    
                    if m == 'c2_param_DG0':

                            temp_obj = project(self.mesh.model['solver_params']['c2'][-1],FS_DG0)


                    if m == 'fiber_direction':
                        
                        Velem0 = VectorElement("CG", self.mesh.model['mesh'].ufl_cell(), 1, quad_scheme="default")
                        Velem0._quad_scheme = 'default'
                        Velem_FS = FunctionSpace(self.mesh.model['mesh'],Velem0)
                        temp_obj = project(self.mesh.model['functions']['f0'],Velem_FS)

                    if m == 'endo_distance':

                        
                        temp_obj =  project(self.mesh.model['functions']['endo_dist'],self.mesh.model['function_spaces']["scalar"])
                               
                    if m == 'Transverse_Angle':

                        
                        temp = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ell'].vector().array().reshape((-1,3)))
                        temp2 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ecc'].vector().array().reshape((-1,3)))
                        temp3 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['err'].vector().array().reshape((-1,3)))
                        self.TA.vector()[:] = (180/np.pi)*(np.arctan(temp3/temp2))

                        temp_obj =  project(self.TA,FS_DG0)


            
                    if m == 'Helical_Angle':

                        
                        temp = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ell'].vector().array().reshape((-1,3)))
                        temp2 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['ecc'].vector().array().reshape((-1,3)))
                        temp3 = np.einsum('ij,ij->i',self.mesh.model['functions']['f0'].vector().array().reshape((-1,3)),self.mesh.model['functions']['err'].vector().array().reshape((-1,3)))
                        self.HA.vector()[:]  = (180/np.pi)*(np.arctan(temp/temp2))

                        temp_obj =  project(self.HA,FS_DG0)



                        #dolfin.parameters["form_compiler"]["representation"] = "quadrature"
                    if m == 'total_stress':
                        temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['total_stress']*
                                        self.mesh.model['functions']['f0']),
                                        self.mesh.model['function_spaces']["scalar"],
                                        form_compiler_parameters={"representation":"uflacs"})

                    if m == 'total_stress_vector':

                            Velem0 = VectorElement("CG",self.mesh.model['mesh'].ufl_cell(), 1, quad_scheme="default")
                            Velem0._quad_scheme = 'default'
                            Velem_FS = FunctionSpace(self.mesh.model['mesh'],Velem0)
                            
                            temp_obj = project((self.mesh.model['functions']['total_stress']*self.mesh.model['functions']['f0']),Velem_FS,
                                        form_compiler_parameters={"representation":"uflacs"})
                            
                    if m == 'total_passive':
                        temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['passive_total_stress']*
                                        self.mesh.model['functions']['f0']),
                                        self.mesh.model['function_spaces']["scalar_for_active"],
                                        form_compiler_parameters={"representation":"uflacs"})
                    if m == 'myofiber_passive':
                        temp_obj = project(inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['Sff']*
                                        self.mesh.model['functions']['f0']),
                                        self.mesh.model['function_spaces']["scalar_for_active"],
                                        form_compiler_parameters={"representation":"uflacs"})                    

                    
                            
                    if m in ['local_theta_vis_fiber','local_theta_vis_sheet','local_theta_vis_sheet_normal',
                                'global_theta_vis_fiber','global_theta_vis_sheet','global_theta_vis_sheet_normal',
                                'stimulus_fiber', 'stimulus_sheet', 'stimulus_sheet_normal',
                                'deviation_fiber', 'deviation_sheet','deviation_sheet_normal',
                                'setpoint_fiber','setpoint_sheet','setpoint_sheet_normal'] and \
                                    'growth' in self.instruction_data['model']:

                            temp_obj = project(self.mesh.model['functions'][m],
                                                self.mesh.model['function_spaces']["scalar_for_growth"],
                                                form_compiler_parameters={"representation":"uflacs"})


                    temp_obj.rename(m,'')
                    
                    self.solution_mesh.write(temp_obj,self.data['time'])
                    

        # Update the t counter for the next step
        self.t_counter = self.t_counter + 1
        self.data['time'] = self.data['time'] + time_step


        '''if self.t_counter == (self.prot.data['no_of_time_steps']-1): # at last time step
            print "LAST TIME STEP, SAVE F0_VS_TIME"
            # save full f0_vs_time
            #if 'kroon_time_constant' in locals():
            if 'fiber_direction' in self.mesh_obj_to_save:
           
                print "SAVING F0 VS TIME ARRAY"
                np.save(self.instruction_data["output_handler"]['mesh_output_path'][0]+"f0_vs_time.npy",f0_vs_time_array)
                self.instruction_data'''

        
        self.data['new_beat'] = new_beat


    def update_data(self, time_step):
        """ Update data after a time step """

        # Update data for the heart-rate
        self.data['heart_rate'] = self.hr.return_heart_rate()

        
        self.circ.updata_data(time_step)

    def return_system_values(self, time_interval=0.01):
        d = dict()
        vol = dict()
        pres = dict()
        flow = dict()
        vol['volume_ventricle'] = self.circ.data['v'][-1]
        vol['volume_aorta'] = self.circ.data['v'][0]
        vol['volume_arteries'] = self.circ.data['v'][1]
        vol['volume_arterioles'] = self.circ.data['v'][2]
        vol['volume_capillaries'] = self.circ.data['v'][3]
        vol['volume_venules'] = self.circ.data['v'][4]
        vol['volume_veins'] = self.circ.data['v'][5]

        pres['pressure_ventricle'] = self.circ.data['p'][-1]
        pres['pressure_aorta'] = self.circ.data['p'][0]
        pres['pressure_arteries'] = self.circ.data['p'][1]
        pres['pressure_arterioles'] = self.circ.data['p'][2]
        pres['pressure_capillaries'] = self.circ.data['p'][3]
        pres['pressure_venules'] = self.circ.data['p'][4]
        pres['pressure_veins'] = self.circ.data['p'][5]

        flow['flow_ventricle_to_aorta'] = self.circ.data['f'][0]
        flow['flow_aorta_to_arteries'] = self.circ.data['f'][1]
        flow['flow_arteries_to_arterioles'] = self.circ.data['f'][2]
        flow['flow_arterioles_to_capillaries'] = self.circ.data['f'][3]
        flow['flow_capillaries_to_venules'] = self.circ.data['f'][4]
        flow['flow_venules_to_veins'] = self.circ.data['f'][5]
        flow['flow_veins_to_ventricle'] = self.circ.data['f'][6]
        

        """if (self.data['time'] > time_interval):
            self.temp_data = \
                self.sim_data[self.sim_data['time'].between(
                    self.data['time']-time_interval, self.data['time'])]

            d['volume_ventricle_max'] = \
                self.temp_data['volume_ventricle'].max()
            d['stroke_volume'] = d['volume_ventricle_max'] - \
                self.temp_data['volume_ventricle'].min()
            d['pressure_ventricle'] = self.temp_data['pressure_ventricle'].mean()
            #d['ejection_fraction'] = self.temp_data['ejection_fraction'].mean()
            d['heart_rate'] = self.data['heart_rate']
            d['cardiac_output'] = d['stroke_volume'] * d['heart_rate']"""
           
            
        return vol, pres,flow

    def write_complete_data_to_sim_data(self):
        """ Writes full data to data frame """
        
    

        for f in list(self.data.keys()):


            if f not in ['Sff','sff_mean','hsl','alpha_f','total_stress_spatial','fr_active']:
                self.sim_data[f][self.write_counter] = self.data[f]

        for f in list(self.circ.data.keys()):
            if (f not in ['p', 'v', 's', 'compliance', 'resistance',
                            'inertance', 'f']):
                self.sim_data[f][self.write_counter] = self.circ.data[f]
        for f in list(self.hr.data.keys()):
            self.sim_data[f][self.write_counter] = self.hr.data[f]

        if (self.br):
            for f in list(self.br.data.keys()):
                self.sim_data[f][self.write_counter] = self.br.data[f]

        if (self.perf):
            for f in list(self.perf.data.keys()):
                self.sim_data[f][self.write_counter] = self.perf.data[f]

        if (self.gr):
            for f in list(self.gr.data.keys()):
                # Add this safety check to prevent KeyError
                if hasattr(self, 'spatial_gr_data_fields') and f not in self.spatial_gr_data_fields:
                    # Only try to write if the key exists in sim_data
                    if f in self.sim_data:
                        self.sim_data[f][self.write_counter] = self.gr.data[f]
                    else:
                        # Skip this growth parameter if sim_data doesn't have the key
                        print("Skipping growth parameter: " + f)

    
        self.sim_data['write_mode'] = 1
        

    def write_complete_data_to_spatial_sim_data(self,rank):
        if self.comm.Get_rank() == 0:

            print 'Writing spatial variables on core id: %0.0f' %rank

        if self.spatial_data_to_mean:

            self.local_spatial_sim_data.at[self.write_counter,'time'] = self.data['time']

            for f in list(self.spatial_hs_data_fields):
                data_field = []
                for i,h in enumerate(self.hs_objs_list):
                    data_field.append(h.data[f]) 
                self.local_spatial_sim_data.at[self.write_counter,f] = np.mean(data_field)

            

            for f in list( self.spatial_myof_data_fields):
                data_field = []
                for h in self.hs_objs_list:
                    data_field.append(h.myof.data[f]) 
                self.local_spatial_sim_data.at[self.write_counter,f] = np.mean(data_field)
            
            


            for f in list(self.spatial_memb_data_fields):
                data_field = []
                for h in self.hs_objs_list:
                    data_field.append(h.memb.data[f]) 
                self.local_spatial_sim_data.at[self.write_counter,f] = np.mean(data_field)


           
           
            '''for f in list(self.spatial_fiber_data_fields):
                data_field = []

                if f == 'f01':
                    d = self.mesh.model['functions']['f0'].vector().get_local()[:,1]
                    data_field.append(d)

                #for i,d in enumerate(self.mesh.model['functions']['f0'].vector().get_local()[:,1]):
                   # data_field.append(d)
                self.local_spatial_sim_data.at[self.write_counter,f] = np.mean(data_field)'''

            #self.mesh.data['f0'] = array

            

            if self.gr:
                for f in list(self.spatial_gr_data_fields):
                    data_field = self.gr.data[f]
                    self.local_spatial_sim_data.at[self.write_counter,f] = np.mean(data_field)
            
            for f in ['Sff','sff_mean','alpha_f']:
                data_field = self.data[f]
                self.local_spatial_sim_data.at[self.write_counter,f] = np.mean(data_field)


        else:

            

            
            if self.gr:
                for f in self.spatial_gr_data_fields:
                    data_field = self.gr.data[f]
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field


            '''for f in self.spatial_hs_data_fields:
                data_field = []
                for h in self.hs_objs_list:
                    data_field.append(h.data[f])
                self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field
                #self.local_spatial_sim_data[f].at[self.write_counter,'time'] = \
                #    self.data['time']

            for f in self.spatial_myof_data_fields:
                data_field = []
                for h in (self.hs_objs_list):
                    data_field.append(h.myof.data[f])
                self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field
                #self.local_spatial_sim_data[f].at[self.write_counter,'time'] = \
                #    self.data['time']
            
            for f in self.spatial_memb_data_fields:
                data_field = []
                for h in list(self.hs_objs_list):
                    #print("h check",np.shape(h.memb.data[f]))
                    data_field.append(h.memb.data[f])
                self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field
            
            
                #self.local_spatial_sim_data[f].at[self.write_counter,'time'] = \
                #    self.data['time']
            if self.gr:
                for f in self.spatial_gr_data_fields:
                    data_field = self.gr.data[f]
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field'''
            


            for f in ['cb_number_density','k_1']:
                data_field = []
                for h in (self.hs_objs_list):
                    data_field.append(h.myof.data[f])
                self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field


            for f in ['Sff','sff_mean','alpha_f']:
                data_field = list(map(lambda x: round(float(x), 2), self.data[f]))
                self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field


            f0_temp = self.mesh.model['functions']['f0'].vector().get_local()[:]
            f0_temp_3n = np.reshape(f0_temp,(self.local_n_of_int_points,3))
            f0_x = f0_temp_3n[:,0]
            f0_y = f0_temp_3n[:,1]
            f0_z = f0_temp_3n[:,2]


            ###since displacement is difiened in CG function space. here to get data in gauss poinst we project it to a qud vector space 
            
            d_temp0 = project(self.mesh.model['functions']['w'].sub(0),self.mesh.model['function_spaces']['fiber_FS'])
            d_temp = d_temp0.vector().get_local()[:]


            
            d_temp_3n = np.reshape(d_temp,(self.local_n_of_int_points,3))
            d_x = d_temp_3n[:,0]
            d_y = d_temp_3n[:,1]
            d_z = d_temp_3n[:,2]

            gdim2 = self.mesh.model['mesh'].geometry().dim()

            self.lcoord = self.mesh.model['function_spaces']['quadrature_space'].\
                tabulate_dof_coordinates().reshape((-1, gdim2))
            lx = self.lcoord[:,0]
            ly = self.lcoord[:,1]
            lz = self.lcoord[:,2]

            endo_dist = self.mesh.model['functions']['endo_dist'].vector().get_local()[:]
            fr_angle = self.mesh.model['functions']["fdiff_ang"].vector().get_local()[:]

            ecc_temp = self.mesh.model['functions']['ecc'].vector().get_local()[:]
            ecc_temp_3n = np.reshape(ecc_temp,(self.local_n_of_int_points,3))
            ecc_x = ecc_temp_3n[:,0]
            ecc_y = ecc_temp_3n[:,1]
            ecc_z = ecc_temp_3n[:,2]


            err_temp= self.mesh.model['functions']['err'].vector().get_local()[:]
            err_temp_3n = np.reshape(err_temp,(self.local_n_of_int_points,3))
            err_x = err_temp_3n[:,0]
            err_y = err_temp_3n[:,1]
            err_z = err_temp_3n[:,2]



            ell_temp= self.mesh.model['functions']['ell'].vector().get_local()[:]
            ell_temp_3n = np.reshape(ell_temp,(self.local_n_of_int_points,3))
            ell_x = ell_temp_3n[:,0]
            ell_y = ell_temp_3n[:,1]
            ell_z = ell_temp_3n[:,2]

            
            for f in self.spatial_fiber_data_fields:
                data_field = []

                if f == 'f01':
                    data_field = list(map(lambda x: round(x, 12), f0_x))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field

                if f == 'f02':
                    data_field = list(map(lambda x: round(x, 12), f0_y))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field

                if f == 'f03':
                    data_field = list(map(lambda x: round(x, 12), f0_z))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field

                if f == 'fr_angle':
                    data_field = list(map(lambda x: round(x, 12), fr_angle))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field


                
                if f == 'dx':
                    data_field = list(map(lambda x: round(x, 6), d_x))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field

                if f == 'dy':
                    data_field = list(map(lambda x: round(x, 6), d_y))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field

                if f == 'dz':
                    data_field = list(map(lambda x: round(x, 6), d_z))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field





        





#### here we need to save the geometric data of fibers based on the number of cores similar to other modeling params
                if self.write_counter == 1:
                    data_mapping = {
                        'lx': lx,
                        'ly': ly,
                        'lz': lz,
                        'endo_dist': endo_dist,
                        'eccx': ecc_x,
                        'eccy': ecc_y,
                        'eccz': ecc_z,
                        'errx': err_x,
                        'erry': err_y,
                        'errz': err_z,
                        'ellx': ell_x,
                        'elly': ell_y,
                        'ellz': ell_z
                    }
                    
                    for data_name, data_list in data_mapping.items():
                        if f == data_name:
                            rounded_data = list(map(float, data_list))
                            self.local_spatial_sim_data[f].iloc[self.write_counter] = rounded_data



            temp0  = inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['Pactive']*
                                        self.mesh.model['functions']['f0'])
            temp= project(temp0,self.mesh.model['function_spaces']["quadrature_space"])        
            active_stress = temp.vector().get_local()[:]

            temp = inner(self.mesh.model['functions']['f0'],
                                        self.mesh.model['functions']['passive_total_stress']*
                                        self.mesh.model['functions']['f0'])

            total_passive = project(temp,self.mesh.model['function_spaces']["scalar"],form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]

            #total_passive = interpolate(temp_DG, self.mesh.model['function_spaces']["quadrature_space"])

            #total_passive = project(temp,self.mesh.model['function_spaces']["quadrature_space"],form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]
        

            
            temp = inner(self.mesh.model['functions']['f0'],
                        self.mesh.model['functions']['myo_passive_PK2']*
                        self.mesh.model['functions']['f0'])
            
            myofiber_passive = project(temp,
                                        self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

            #myo_FS = Function(self.mesh.model['function_spaces']['quadrature_space'])
            
            myo_Sff = project(self.mesh.model['functions']['Sff'],
                              self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]
          


            temp = inner(self.mesh.model['functions']['f0'],
                        self.mesh.model['functions']['bulk_passive']*
                        self.mesh.model['functions']['f0'])
            bulk_passive = project(temp,
                    self.mesh.model['function_spaces']["scalar"],form_compiler_parameters={"representation":"uflacs"}).vector().get_local()[:]

            temp = inner(self.mesh.model['functions']['f0'],
                        self.mesh.model['functions']['incomp_stress']*
                        self.mesh.model['functions']['f0'])

            incomp_stress = project(temp,
                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

            hs_length =project(self.mesh.model['functions']['hsl'], 
                                    self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]



            fiber_strain = project(self.mesh.model['functions']['fiber_strain'],
                              self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]
            
            Ell = project(self.mesh.model['functions']['Ell'],
                              self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]
            Err = project(self.mesh.model['functions']['Err'],
                              self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]
            Ecc = project(self.mesh.model['functions']['Ecc'],
                              self.mesh.model['function_spaces']["quadrature_space"]).vector().get_local()[:]

# Create a dictionary mapping the keys to the lists
            data_mapping = {
            'active_stress': active_stress,
            'total_passive': total_passive,
            'myofiber_passive': myofiber_passive,
            'Sff_mesh': myo_Sff,
            'bulk_passive': bulk_passive,
            'incomp_stress': incomp_stress,
            'hs_length' : hs_length
            }


            ### high res data for more accuracy
            data_mapping2 = {
            
            'fiber_strain' : fiber_strain,
            'Ell': Ell,
            'Err': Err,
            'Ecc': Ecc
            }

            for f in self.spatial_extra:
                data_field = []
                
                # Check if the key exists in the mapping
                if f in data_mapping:
                    data_field = list(map(lambda x: round(float(x), 1), data_mapping[f]))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field

                if f in data_mapping2:
                    data_field = list(map(lambda x: round(float(x), 5), data_mapping2[f]))
                    self.local_spatial_sim_data[f].iloc[self.write_counter] = data_field

            

    def check_output_directory_folder(self, path=""):
        """ Check output folder"""
        output_dir = os.path.dirname(path)
        print('output_dir %s' % output_dir)
        if not os.path.isdir(output_dir):
            print('Making output dir')
            os.makedirs(output_dir)

    

    def check_and_handle_large_integers(self, data_dict):
        """
        Check and handle abnormally large integers in a DataFrame.

        :param df: The DataFrame to check.
        :return: The cleaned DataFrame.
        """
        print ("check_and_handle_large_integers")
        
        MAX_VALUE = 2147483647
        MAX_VALUE = 998
        large_value_locations = []
        
        for key, df in data_dict.items():
        
    # Find large values
            large_values = df > MAX_VALUE
            
            if large_values.any().any():
                # Find indices of large values
                indices = large_values.stack()[large_values.stack()].index
                for row_idx, col_idx in indices:
                    # Ensure indices are valid for iloc
                    if isinstance(row_idx, int) and isinstance(col_idx, int):
                        large_value = df.iloc[row_idx, col_idx]
                        large_value_locations.append((key, row_idx, col_idx, large_value))
                        df.iloc[row_idx, col_idx] = None  # Replace large value with None

            data_dict[key] = df

        if large_value_locations:
                print("Abnormally large values found and handled at the following locations:")
                for key, row_idx, col_idx, value in large_value_locations:
                    print("Key:", key, "Row Index:", row_idx, "Column Index:", col_idx, "Value:", value)


        return data_dict
    
    # SARA: Initialize selected global/spatial output and validate DOF ownership.
    def _buffered_setup(self, output_struct):
        """Initialize selected output, with no modification to mechanical state."""
        config = _rahat_read_buffered_config(output_struct)
        error = None
        try:
            self._buffered_field_specs = self._resolve_buffered_fields(
                config['selected_spatial_fields'])
            if config['selected_spatial_fields']:
                qspace = self.mesh.model['function_spaces']['quadrature_space']
                ids = np.asarray(self.dofmap)
                if ids.shape != (self.local_n_of_int_points,):
                    raise ValueError('Scalar quadrature DOFs do not match local material points')
                # get_local() is in vector ownership order, not a sorted
                # coordinate order. Detect incompatible local maps explicitly.
                if hasattr(qspace.dofmap(), 'ownership_range'):
                    lo, hi = qspace.dofmap().ownership_range()
                    if not np.array_equal(ids, np.arange(lo, hi)):
                        raise ValueError('Quadrature DOF map differs from vector ownership order')
        except Exception as exc:
            error = str(exc)
        _rahat_collective_check(self.comm, error, 'Buffered output configuration')
        signatures = self.comm.allgather(self._buffered_field_specs)
        if any(signature != signatures[0] for signature in signatures):
            raise RuntimeError('Spatial field definitions differ between MPI ranks')
        self._buffered_reference_mesh = self.mesh
        self._buffered_local_dofs = np.asarray(self.dofmap).copy()
        self.buffered = _RahatBufferedOutput(self.comm, config,
            self.prot.data['no_of_time_steps'], self.local_n_of_int_points,
            self.global_n_of_int_points, self.dofmap_list)
        self.global_csv_frequency = config['global_csv_frequency_n']
        self.spatial_csv_frequency = config['spatial_csv_frequency_n']
        self.mesh_output_frequency = config['mesh_frequency_n']
        self.output_batch_size = config['batch_size']
        # Global output keeps Rahat's existing data keys and sampling routine.
        self.sim_data = None
        error = None
        if self.comm.Get_rank() == 0:
            try:
                self.sim_data = self.create_data_structure(
                    self.output_batch_size-1, frequency=1)
                self.sim_data['write_mode'] = 1
            except Exception as exc:
                error = str(exc)
        _rahat_collective_check(self.comm, error, 'Global buffer allocation')
        self.local_spatial_sim_data = {}
        if self.comm.Get_rank() == 0:
            self.spatial_sim_data = {}
        self.buffered.prepare_directory(output_struct.get('mesh_output_path', [None])[0])
        self.buffered.set_global_schema(self.sim_data)
        if self.buffered.fields:
            self._write_buffered_reference()

    # SARA: Resolve only requested fields, including scalar myosin populations.
    def _resolve_buffered_fields(self, fields):
        """Resolve names against Rahat's own model, not Sara's extra modules."""
        fn = self.mesh.model['functions']
        direct = {'Sff': ('data', 'Sff'), 'sff_mean': ('data', 'sff_mean'),
                  'alpha_f': ('data', 'alpha_f'), 'hs_length': ('data', 'hsl'),
                  'hsl': ('data', 'hsl'), 'cb_stress': ('attribute', 'cb_stress_list'),
                  'pass_stress_feedback': ('attribute', 'pass_stress_list')}
        tensor = {'active_stress': 'Pactive', 'total_passive': 'passive_total_stress',
                  'myofiber_passive': 'myo_passive_PK2', 'bulk_passive': 'bulk_passive',
                  'incomp_stress': 'incomp_stress', 'total_stress_spatial': 'total_stress',
                  'total_stress': 'total_stress'}
        for name, key in tensor.items():
            if key in fn and 'f0' in fn:
                direct[name] = ('fiber_stress', key)
        for name, key in (('Sff_mesh','Sff'), ('fiber_strain','fiber_strain'),
                          ('fr_angle','fdiff_ang'), ('endo_dist','endo_dist')):
            if key in fn:
                direct[name] = ('project', key)
        if ('pressure_variable' in self.mesh.model['uflforms'].parameters):
            direct['imp_pressure'] = ('imp_pressure', None)
        for name, key in (('f01', ('f0',0)), ('f02', ('f0',1)), ('f03', ('f0',2)),
                          ('dx', ('w',0)), ('dy', ('w',1)), ('dz', ('w',2)),
                          ('eccx', ('ecc',0)), ('eccy', ('ecc',1)), ('eccz', ('ecc',2)),
                          ('errx', ('err',0)), ('erry', ('err',1)), ('errz', ('err',2)),
                          ('ellx', ('ell',0)), ('elly', ('ell',1)), ('ellz', ('ell',2))):
            if key[0] in fn:
                direct[name] = ('component', key)
        # Explicit prefixes disambiguate same-name scalar MyoSim states.
        for level, obj in (('myofilaments', self.hs.myof),
                           ('membranes', self.hs.memb), ('half_sarcomeres', self.hs)):
            for name, value in obj.data.items():
                try:
                    arr = np.asarray(value)
                except (ValueError, TypeError):
                    continue
                if arr.ndim == 0 and arr.dtype.kind in 'biuf':
                    spec = ('state', (level, name))
                    direct.setdefault(name, spec)
                    direct[level + '.' + name] = spec
        if self.gr:
            for name, value in self.gr.data.items():
                if np.asarray(value).shape == (self.local_n_of_int_points,):
                    direct[name] = ('growth', name)
        # lx/ly/lz are immutable one-row geometry CSVs, not time histories.
        unknown = sorted(set(fields)-set(direct))
        if unknown:
            raise ValueError('Unavailable spatial_csv_fields: %s. Available: %s' %
                             (', '.join(unknown), ', '.join(sorted(direct))))
        return dict((f, direct[f]) for f in fields)

    # SARA: Export immutable Gauss-point coordinates and IDs.
    def _write_buffered_reference(self):
        qspace = self.mesh.model['function_spaces']['quadrature_space']
        error = None
        local = None
        try:
            xyz = qspace.tabulate_dof_coordinates().reshape((-1, 3))
            if xyz.shape != (self.local_n_of_int_points, 3):
                raise ValueError('Reference coordinates do not match owned quadrature DOFs')
            local = {'quadrature_dof': xyz}
        except Exception as exc:
            error = str(exc)
        _rahat_collective_check(self.comm, error, 'Reference coordinates')
        # Assemble output-only local axes in the same scalar quadrature space
        # as the CSV fields (rather than assuming vector DOF interleaving).
        fn = self.mesh.model['functions']
        for name in ('ecc', 'err', 'ell'):
            if name in fn:
                local[name] = np.column_stack([
                    project(fn[name][i], qspace).vector().get_local()[:]
                    for i in range(3)])
        if 'endo_dist' in fn:
            local['norm_dist_endo'] = project(
                fn['endo_dist'], qspace).vector().get_local()[:]
        self.buffered.write_reference(local)

    # SARA: Extract requested states/stresses on the scalar quadrature space.
    def _extract_buffered_spatial(self):
        """Evaluate only the requested scalar fields at the output sampling point."""
        qspace = self.mesh.model['function_spaces']['quadrature_space']
        fn = self.mesh.model['functions']
        values = {}
        cache = {}
        for field in self.buffered.fields:
            spec = self._buffered_field_specs[field]
            error = None
            try:
                if spec not in cache:
                    kind, key = spec
                    if kind == 'data':
                        result = self.data[key]
                    elif kind == 'attribute':
                        result = getattr(self, key)
                    elif kind == 'growth':
                        result = self.gr.data[key]
                    elif kind == 'state':
                        level, name = key
                        if level == 'myofilaments':
                            result = [h.myof.data[name] for h in self.hs_objs_list]
                        elif level == 'membranes':
                            result = [h.memb.data[name] for h in self.hs_objs_list]
                        else:
                            result = [h.data[name] for h in self.hs_objs_list]
                    else:
                        if kind == 'fiber_stress':
                            f0 = fn['f0']
                            expression = inner(f0, fn[key]*f0)
                        elif kind == 'project':
                            expression = fn[key]
                        elif kind == 'imp_pressure':
                            expression = self.mesh.model['uflforms'].parameters['pressure_variable']
                        elif kind == 'component':
                            name, i = key
                            expression = fn[name].sub(0)[i] if name == 'w' else fn[name][i]
                        else:
                            raise ValueError('Unknown spatial output specification: ' + str(spec))
                        if kind == 'fiber_stress' and key in (
                                'passive_total_stress', 'bulk_passive', 'total_stress'):
                            # These hold the Guccione exponentials.  Projecting them
                            # straight onto the quadrature space makes FFC compile
                            # them with quadrature representation, which takes
                            # effectively forever.  Go through DG1 with uflacs, as
                            # implement_time_step does for pass_stress_list.
                            temp_DG = project(expression,
                                FunctionSpace(self.mesh.model['mesh'], "DG", 1),
                                form_compiler_parameters={"representation":"uflacs"})
                            result = interpolate(temp_DG, qspace).vector().get_local()[:]
                        else:
                            result = project(expression, qspace).vector().get_local()[:]
                    cache[spec] = np.asarray(result, dtype=float)
                values[field] = cache[spec]
                if values[field].shape != (self.local_n_of_int_points,) or \
                        not np.isfinite(values[field]).all():
                    raise ValueError('Expected finite scalar values at every local Gauss point')
            except Exception as exc:
                error = str(exc)
            _rahat_collective_check(self.comm, error, 'Spatial field ' + field)
        return values

    # SARA: Advance the independent global/spatial buffers every due step.
    def _record_buffered_output(self, new_beat=False):
        writer = self.buffered
        # Every mechanical step observes the beat, even if neither CSV is due.
        writer.observe_beat(new_beat, self.t_counter, float(self.data['time']), self.sim_data)
        global_due = self.t_counter % self.global_csv_frequency == 0
        spatial_due = writer.spatial_sampling_enabled() and self.t_counter % self.spatial_csv_frequency == 0
        if not (global_due or spatial_due):
            return
        error = None
        if writer.fields and (self.mesh is not self._buffered_reference_mesh or
                self.local_n_of_int_points != writer.local_count or
                not np.array_equal(self.dofmap, self._buffered_local_dofs)):
            error = 'Mesh/DOF layout changed; cannot mix material-point identities'
        _rahat_collective_check(self.comm, error, 'Quadrature output mapping')
        error = None
        if global_due and self.comm.Get_rank() == 0:
            old_counter = self.write_counter
            try:
                self.write_counter = writer.global_count
                self.write_complete_data_to_sim_data()
            except Exception as exc:
                error = str(exc)
            finally:
                self.write_counter = old_counter
        _rahat_collective_check(self.comm, error, 'Global output extraction')
        if spatial_due:
            error = None
            try:
                writer.put_spatial(self._extract_buffered_spatial(),
                                   float(self.data['time']))
            except Exception as exc:
                error = str(exc)
            _rahat_collective_check(self.comm, error, 'Spatial output extraction')
        writer.global_count += int(global_due)
        writer.spatial_count += int(spatial_due)
        if (writer.global_count >= writer.batch_size or
                writer.spatial_count >= writer.batch_size):
            writer.flush(self.sim_data)

    # SARA: Flush bounded buffers while retaining legacy output.
    def handle_output(self, outputstruct):
        """Flush selected batches or retain legacy main CSV behavior."""
        if getattr(self, 'optimized_output', False):
            self.buffered.flush(self.sim_data)
            return
        if outputstruct and self.comm.Get_rank() == 0:
            if self.output_data_str:
                # Save main simulation data to data.csv
                output_sim_data = pd.DataFrame(data=self.sim_data)
                output_sim_data.to_csv(self.output_data_str)
        return

    def rebuild_from_perturbations(self):
        """ builds system arrays that could change during simulation """

        for i, v in enumerate(self.circ.model['compartment_list']):
            r = self.circ.data[('%s_resistance' % v)]
            self.circ.data['resistance'][i] = r

        for i, v in enumerate(self.circ.model['compartment_list']):
            if (i < (self.circ.model['no_of_compartments']-1)):
                c = self.circ.data[('%s_compliance' % v)]
                self.circ.data['compliance'][i] = c

    def return_spherical_radius(self,xc,yc,zc,x,y,z):

        return ((xc-x)**2+(yc-y)**2+(zc-z)**2)**0.5 
    
    def return_cylindrical_radius(self,yc,zc,y,z):

        return ((yc-y)**2+(zc-z)**2)**0.5 

    def initialize_dof_mapping(self):
        
        """Lets handle dof mapping for quadrature points """
        if self.comm.Get_rank() == 0:
            print 'Initializing dof mapping'
        self.dofmap_list = []
        self.dofmap = self.mesh.model['function_spaces']['quadrature_space'].dofmap().dofs()
        
        # Send dof mapping and list of coords to root core (i.e. 0)
        if self.comm.Get_rank() != 0:
            self.comm.send(self.dofmap,dest = 0, tag = 0)
        else: # Root core recieves  from other cores
            self.dofmap_list.append(self.dofmap)
            for i in range(1,self.comm.Get_size()):
                self.dofmap_list.append(self.comm.recv(source = i, tag = 0))
        # Now broadcast the list to all cores
        self.dofmap_list = \
            self.comm.bcast(self.dofmap_list)
    
    def initialize_integer_points(self):

        if self.comm.Get_rank() == 0:
            print 'Initializing integer points on each core.'
        # half_sarcomere parameters spatially 
        # 4 comes from using degree 2
        #self.hs_params_mesh = dict()
        self.local_n_of_int_points = \
            4 * np.shape(self.mesh.model['mesh'].cells())[0]
        
        """ Calculate the total no of integration points"""
        # First on the root core
        self.global_n_of_int_points = \
            self.comm.reduce(self.local_n_of_int_points)
        # Then broadcast to all other cores
        self.global_n_of_int_points = \
            self.comm.bcast(self.global_n_of_int_points)

        """ Now generate a list (with len = total num of cores) """
        # that holds the num of integer points for each core
        self.int_points_per_core = \
                np.zeros(self.comm.Get_size())
        # Send local num of integer points to root core (i.e. 0)
        if self.comm.Get_rank() != 0:
            self.comm.send(self.local_n_of_int_points,dest = 0, tag = 1)
        else: # Root core recieves local num of int points from other cores
            self.int_points_per_core[0] = self.local_n_of_int_points
            for i in range(1,self.comm.Get_size()):
                self.int_points_per_core[i] = \
                    self.comm.recv(source = i, tag = 1)
        # Now broadcast the list to all cores
        self.int_points_per_core = \
            self.comm.bcast(self.int_points_per_core)

        if self.comm.Get_rank() == 1:
            print 'Total no if int points is %0.0f'\
                %self.global_n_of_int_points
            
    def handle_coordinates_of_geometry(self):

        """ Handle the coordinates of quadrature (integer) points"""
        gdim = self.mesh.model['mesh'].geometry().dim()

        self.coord = self.mesh.model['function_spaces']['quadrature_space'].\
                tabulate_dof_coordinates().reshape((-1, gdim))
        if self.comm.Get_rank()!=0:
                self.comm.send(self.coord,dest=0,tag = 3)
        else:
            for i in range(1,self.comm.Get_size()):
                self.coord = \
                        np.append(self.coord,
                            self.comm.recv(source = i, tag = 3),axis = 0)
        
        self.coord = self.comm.bcast(self.coord)

        """Handle the coordinates """
        x_coord = []
        y_coord = []
        z_coord = []
        for i, c in enumerate(self.coord):
            x_coord.append(c[0])
            y_coord.append(c[1])
            z_coord.append(c[2])

        self.x_coord = np.array(x_coord)
        self.y_coord = np.array(y_coord)
        self.z_coord = np.array(z_coord)

        print 'dimensions of LV'
        print self.z_coord.min()
        print self.x_coord.max()
    
    def handle_apex_contractility(self,instruction_data):

        """ Reduce the contractility of gaussian points near apex"""
        # First assume the corrdinates of apex
        xc = 0.0
        yc = 0.0
        zc = self.z_coord.min()
        if self.comm.Get_rank()==0:
            print 'Z of apex:'
            print zc

        # then calculate the distance of all gaussian points wrt apex
        self.apex_r = []
        for i,p in enumerate(self.z_coord):
            self.apex_r.append(self.return_spherical_radius(xc,yc,zc,
                                self.x_coord[i],self.y_coord[i],self.z_coord[i]))
        self.apex_r = np.array(self.apex_r)
        
        #now build an array for storing radius of apex for local integer points
        self.apex_r_local = np.zeros(self.local_n_of_int_points)
        for i,j in enumerate(self.dofmap):
            self.apex_r_local[i] = self.apex_r[j]

        # Now start selecting the points and change the active properties
        if 'apex_contractility' in instruction_data['mesh']:
            apex_components = []
            for ci,comp in enumerate(instruction_data['mesh']['apex_contractility']['components']):
                apex_components.append(dict())
                for k in comp.keys():
                    apex_components[ci][k] = comp[k][0]
            
                # then apply
                indicies = np.where(self.apex_r<self.apex_r.max()*\
                    apex_components[ci]['radius_ratio'])

                mask = np.isin(self.dofmap,indicies)
                hs_list = np.array(self.hs_objs_list)

                for i,j  in enumerate(hs_list[mask]):
                    r = self.apex_r_local[mask][i]
                    if apex_components[ci]['level']=='myofilaments':
                        #j.myof.data[apex_components[ci]['variable']] *= \
                        #    apex_components[ci]['factor']
                        p = j.myof.data[apex_components[ci]['variable']]
                        j.myof.data[apex_components[ci]['variable']] = \
                            p * (1-apex_components[ci]['factor']) * r / \
                                (self.apex_r.max()*apex_components[ci]['radius_ratio']) + \
                                   p * apex_components[ci]['factor']
                    elif apex_components[ci]['level']=='memberanes':
                        #j.memb.data[apex_components[ci]['variable']] *= \
                        #    apex_components[ci]['factor']
                        p = j.memb.data[apex_components[ci]['variable']]
                        j.memb.data[apex_components[ci]['variable']] = \
                            p * (1-apex_components[ci]['factor']) * r / \
                                (self.apex_r.max()*apex_components[ci]['radius_ratio']) + \
                                   p * apex_components[ci]['factor']
    
    def handle_hs_visualization_on_mesh(self):

        # assign the values from the half-sarcomere isntances
        # to spatial variables that baroreflex can regulate
        # (for visualizaton purpose)
        for p in ['k_1','k_3','k_on'] :
            for i, h in enumerate(self.hs_objs_list):
                self.mesh.data[p][i] = h.myof.data[p]
            self.mesh.model['functions'][p].vector()[:] = \
                  self.mesh.data[p]
        for p in ['k_act','k_serca']:
            for i, h in enumerate(self.hs_objs_list):
                self.mesh.data[p][i] = h.memb.data[p]
            self.mesh.model['functions'][p].vector()[:] = \
                  self.mesh.data[p]

    def handle_infarct(self,infarct_struct):


        ### note MM: here we can assign the acute MI since it can start at any time. for chronic MI we use het function as an initialization 

        self.infarct_model = dict()
        for inf in infarct_struct.keys():
            self.infarct_model[inf] = infarct_struct[inf][0]
        #define the initial point of infarcted region 
        y_m = 0
        z_m = self.z_coord.min() * self.infarct_model['z_ratio']
        z_m_upper = z_m * 0.99
        z_m_lower = z_m * 1.01

        x_mid_vent_slice = \
            self.x_coord[np.where((self.z_coord>=z_m_lower)&\
                        (self.z_coord<=z_m_upper))]
        x_m = x_mid_vent_slice.max()


        radius = []



        for i,p in enumerate(self.z_coord):
            radius.append(self.return_spherical_radius(x_m,y_m,z_m,
                                    self.x_coord[i],
                                    self.y_coord[i],
                                    self.z_coord[i]))
        radius = np.array(radius)






        local_points_r = np.zeros(self.local_n_of_int_points)
        for i,j in enumerate(self.dofmap):
            local_points_r[i] = radius[j]

        infarct_regions = np.where(local_points_r<=self.infarct_model['infarct_radius'])[0]
        border_zone_regions = \
            np.where((local_points_r >= self.infarct_model['infarct_radius']) &\
                    (local_points_r <= self.infarct_model['boundary_zone_radius']))[0]
        
        return infarct_regions, border_zone_regions
    
