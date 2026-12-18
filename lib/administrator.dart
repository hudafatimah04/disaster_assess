import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:http/http.dart' as http;
import 'package:latlong2/latlong.dart';

typedef Json = Map<String, dynamic>;

const events = [
  (
    'Palisades wildfire',
    'Pacific Palisades, California, USA',
    'wildfire',
    [
      -118.55362550149366,
      34.04153699138636,
      -118.53708409829564,
      34.05502801251589,
    ],
    ['2024-11-20', '2025-01-06', '2025-01-08', '2025-02-10'],
  ),
  (
    'Valencia floods',
    'Paiporta, Valencia, Spain',
    'flood',
    [-0.426, 39.411, -0.401, 39.436],
    ['2024-10-01', '2024-10-28', '2024-10-30', '2024-12-10'],
  ),
  (
    'Kashmir cloudbursts',
    'Chashoti, Kishtwar, Jammu and Kashmir',
    'flood',
    [76.2725, 33.3735, 76.286, 33.385],
    ['2025-07-15', '2025-08-13', '2025-08-15', '2025-09-14'],
  ),
];
const stages = [
  'Check setup',
  'Discover local imagery',
  'Acquire satellite imagery',
  'Align and validate rasters',
  'Run AI inference',
  'Load roads and facilities',
  'Calculate severity',
  'Publish layers',
];
const layerNames = {
  'damage': 'AI damage',
  'severity': 'Severity',
  'debris': 'Estimated debris',
  'road': 'Roads',
  'facility': 'Essential facilities',
};

class Administrator extends StatefulWidget {
  const Administrator({super.key, required this.api});
  final String api;

  @override
  State<Administrator> createState() => _AdministratorState();
}

class _AdministratorState extends State<Administrator> {
  final map = MapController();
  final detailsScroll = ScrollController();
  final form = GlobalKey<FormState>();
  final dates = List.generate(4, (_) => TextEditingController());
  final layers = <String>{'damage', 'severity', 'debris', 'road', 'facility'};
  int eventIndex = 0;
  List<double> bounds = [...events.first.$4];
  bool reopenLatestImagery = false;
  LatLng? corner;
  bool picking = false;
  bool satellite = true;
  bool treatUnclassifiedAsDamaged = true;
  bool fullGrid = true;
  bool running = false;
  bool viewingSaved = false;
  bool ready = false;
  bool choosingRoute = false;
  bool routeLoading = false;
  String? problem;
  String? routeProblem;
  Json? status;
  Json? result;
  Json? selection;
  Json? routeInfo;
  String? runId;
  LatLng? routeOrigin;
  LatLng? routeDestination;
  List<LatLng> routeLine = [];
  Timer? pollTimer;
  Timer? liveRetry;
  bool monitor = false;
  final occurred = TextEditingController();
  final liveType = TextEditingController();

  @override
  void initState() {
    super.initState();
    loadDates();
  }

  void loadDates() {
    liveRetry?.cancel();
    occurred.clear();
    liveType.text = events[eventIndex].$3;
    for (var i = 0; i < dates.length; i++) {
      dates[i].text = events[eventIndex].$5[i];
    }
  }

  @override
  void dispose() {
    pollTimer?.cancel();
    for (final field in dates) {
      field.dispose();
    }
    detailsScroll.dispose();
    map.dispose();
    liveRetry?.cancel();
    occurred.dispose();
    liveType.dispose();
    super.dispose();
  }

  LatLng point(dynamic value) =>
      LatLng((value[1] as num).toDouble(), (value[0] as num).toDouble());
  List<LatLng> points(dynamic value) => (value as List).map(point).toList();
  LatLng get midpoint =>
      LatLng((bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2);
  List<LatLng> get corners => [
    LatLng(bounds[1], bounds[0]),
    LatLng(bounds[3], bounds[0]),
    LatLng(bounds[3], bounds[2]),
    LatLng(bounds[1], bounds[2]),
  ];

  void fit() {
    if (ready) {
      map.fitCamera(
        CameraFit.bounds(
          bounds: LatLngBounds(corners.first, corners[2]),
          padding: const EdgeInsets.all(34),
        ),
      );
    }
  }

  void chooseEvent(int index) {
    reopenLatestImagery = false;
    setState(() {
      eventIndex = index;
      bounds = [...events[index].$4];
      loadDates();
      picking = false;
      corner = null;
      status = null;
      problem = null;
      result = null;
      selection = null;
      runId = null;
      choosingRoute = false;
      routeLoading = false;
      routeOrigin = null;
      routeDestination = null;
      routeLine = [];
      routeInfo = null;
      routeProblem = null;
    });
    fit();
  }

  void tapMap(LatLng p) {
    if (!picking || running) return;
    liveRetry?.cancel();
    if (corner == null) {
      setState(() => corner = p);
      return;
    }
    final a = corner!;
    if ((a.latitude - p.latitude).abs() < .0001 ||
        (a.longitude - p.longitude).abs() < .0001) {
      return;
    }
    setState(() {
      bounds = [
        math.min(a.longitude, p.longitude),
        math.min(a.latitude, p.latitude),
        math.max(a.longitude, p.longitude),
        math.max(a.latitude, p.latitude),
      ];
      picking = false;
      corner = null;
      result = null;
      selection = null;
      status = null;
      runId = null;
      choosingRoute = false;
      routeLoading = false;
      routeOrigin = null;
      routeDestination = null;
      routeLine = [];
      routeInfo = null;
      routeProblem = null;
    });
    fit();
    if (reopenLatestImagery) {
      reopenLatestImagery = false;
      showLatestImagery();
    }
  }

  Future<void> showLatestImagery() async {
    final region = [...bounds];
    Json? result;
    String? error;
    var loading = false;
    final pickRegion = await showDialog<bool>(
      context: context,
      builder: (context) => StatefulBuilder(
        builder: (context, update) {
          final scene = result?['scene'] as Json?;
          final preview = scene?['preview_png'] as String?;
          return AlertDialog(
            title: const Text('Latest satellite imagery'),
            content: SizedBox(
              width: 680,
              child: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Search Sentinel-2 over the current map selection.',
                    ),
                    Text(
                      '${region.map((value) => value.toStringAsFixed(5)).join(', ')} (W, S, E, N)',
                    ),
                    if (loading) ...[
                      const LinearProgressIndicator(),
                      const Text('Checking the Copernicus catalog…'),
                    ],
                    if (error != null) Text(error!),
                    if (result != null)
                      Text('Requested (UTC) · ${result!['requested_at']}'),
                    if (result?['cached'] == true)
                      const Text('Saved preview (no new search).'),
                    if (result != null && scene == null)
                      const Text(
                        'No image with at least 90% verified usable area retrieved in the last 30 days.',
                      ),
                    if (scene != null) ...[
                      Text(
                        "Usable area: ${scene['valid_percent']}% (${scene['provider']})",
                      ),
                      Text('Captured (UTC) · ${scene['captured_at']}'),
                      SelectableText('Scene ID · ${scene['id']}'),
                      if (preview != null)
                        InteractiveViewer(
                          maxScale: 8,
                          child: Image.memory(
                            base64Decode(preview),
                            width: 620,
                            height: 350,
                            fit: BoxFit.contain,
                            errorBuilder: (_, _, _) => const Text(
                              'Scene found. Copernicus preview could not be loaded.',
                            ),
                          ),
                        )
                      else
                        Text(
                          scene['preview_error'] as String? ??
                              'Scene found. The cropped image is unavailable.',
                        ),
                    ],
                  ],
                ),
              ),
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(context),
                child: const Text('Close'),
              ),
              TextButton(
                onPressed: loading || running
                    ? null
                    : () => Navigator.pop(context, true),
                child: const Text('Select region on map'),
              ),
              FilledButton(
                onPressed: loading
                    ? null
                    : () async {
                        update(() {
                          loading = true;
                          result = null;
                          error = null;
                        });
                        try {
                          final response = await request(
                            '/admin/latest-imagery',
                            data: {'bounds': region},
                            timeout: const Duration(seconds: 180),
                          );
                          if (context.mounted) update(() => result = response);
                        } catch (failure) {
                          if (context.mounted) {
                            update(() => error = failure.toString());
                          }
                        } finally {
                          if (context.mounted) update(() => loading = false);
                        }
                      },
                child: const Text('Fetch latest clear image'),
              ),
            ],
          );
        },
      ),
    );
    if (mounted && pickRegion == true) {
      setState(() {
        reopenLatestImagery = true;
        picking = true;
        corner = null;
      });
    }
  }

  Future<Json> request(
    String path, {
    Json? data,
    Duration timeout = const Duration(seconds: 25),
  }) async {
    final uri = Uri.parse('${widget.api}$path');
    final response =
        await (data == null
                ? http.get(uri)
                : http.post(
                    uri,
                    headers: {'Content-Type': 'application/json'},
                    body: jsonEncode(data),
                  ))
            .timeout(timeout);
    final decoded = jsonDecode(response.body) as Json;
    if (response.statusCode >= 400) {
      throw Exception(decoded['error'] ?? 'HTTP ${response.statusCode}');
    }
    return decoded;
  }

  Future<void> start({
    bool savedOnly = false,
    String? retryId,
    bool recent = false,
    bool live = false,
  }) async {
    if (running || (!live && !recent && !form.currentState!.validate())) return;
    liveRetry?.cancel();
    final event = DateTime.tryParse(occurred.text.trim());
    final latestSaved = live && savedOnly && occurred.text.trim().isEmpty;
    if (live &&
        !latestSaved &&
        (event == null ||
            !event.isBefore(DateTime.now()) ||
            !RegExp(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$')
                .hasMatch(occurred.text.trim()) ||
            event.toIso8601String().substring(0, 16).replaceFirst('T', ' ') !=
                occurred.text.trim() ||
            liveType.text.trim().isEmpty)) {
      setState(
        () =>
            problem = 'Enter a past disaster time (YYYY-MM-DD HH:mm) and type.',
      );
      return;
    }
    pollTimer?.cancel();
    setState(() {
      running = true;
      problem = null;
      result = null;
      selection = null;
      runId = null;
      choosingRoute = false;
      routeLoading = false;
      routeOrigin = null;
      routeDestination = null;
      routeLine = [];
      routeInfo = null;
      routeProblem = null;
      status = {
        'step': 0,
        'state': 'running',
        'message': 'Submitting assessment...',
      };
    });
    try {
      final run = await request(
        '/admin/assessments',
        data: {
          'optical_retry': ?retryId,
          'location': events[eventIndex].$2,
          'type': live ? liveType.text.trim() : events[eventIndex].$3,
          'bounds': bounds,
          if (!recent) 'force_full_predictions': fullGrid,
          if (live && !latestSaved)
            'event_time_utc': event!.toUtc().toIso8601String(),
          'sensor_mode': live
              ? 'live'
              : recent
              ? 'optical_pair'
              : 'paired',
          if (savedOnly) 'saved_only': true,
          'before': [dates[0].text, dates[1].text],
          'after': [dates[2].text, dates[3].text],
        },
      );
      if (!mounted) return;
      runId = run['id'] as String;
      viewingSaved = run['saved'] == true;
      await refreshRun();
    } catch (error) {
      if (mounted) {
        setState(() {
          problem = savedOnly
              ? 'Could not open saved result. $error'
              : 'Could not start assessment. $error';
          running = false;
          status = null;
        });
      }
    }
  }

  Future<void> refreshRun() async {
    final id = runId;
    if (id == null) return;
    try {
      final next = await request('/admin/assessments/$id');
      if (!mounted || id != runId) return;
      setState(() {
        status = next;
        problem = null;
      });
      if (next['state'] == 'running') {
        pollTimer = Timer(const Duration(seconds: 2), refreshRun);
        return;
      }
      if (next['state'] == 'waiting' && monitor) {
        liveRetry = Timer(const Duration(minutes: 30), () {
          if (mounted && monitor && !picking && runId == id) start(live: true);
        });
      }
      if (next['state'] == 'complete' || (next['step'] as int) >= 5) {
        try {
          final output = await request('/admin/assessments/$id/map');
          if (mounted && id == runId) setState(() => result = output);
        } catch (error) {
          if (mounted && id == runId && next['state'] == 'complete') {
            setState(() => problem = 'Unable to load the result map. $error');
          }
        }
      }
      if (mounted && id == runId) setState(() => running = false);
    } catch (_) {
      if (!mounted || id != runId) return;
      setState(
        () =>
            problem = 'Backend connection lost. Retrying assessment status...',
      );
      pollTimer = Timer(const Duration(seconds: 4), refreshRun);
    }
  }

  void showOptical(Json previews, List<String> phases) {
    final id = runId;
    if (id == null &&
        !phases.every((phase) => previews[phase]['path'] is String)) {
      return;
    }
    showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Before and after imagery'),
        content: SizedBox(
          width: 900,
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              for (final phase in phases)
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.all(4),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Image.network(
                          (previews[phase]['url'] as String?) ??
                              '${widget.api}${previews[phase]['path'] ?? '/admin/assessments/$id/${previews[phase]['file']}'}',
                          webHtmlElementStrategy: previews[phase]['url'] == null
                              ? WebHtmlElementStrategy.never
                              : WebHtmlElementStrategy.prefer,
                          fit: BoxFit.contain,
                          height: 280,
                          errorBuilder: (_, _, _) =>
                              const Text('Image unavailable'),
                        ),
                        Text(
                          '${phase == 'before' ? 'Before' : 'After'} · ${previews[phase]['date'] ?? 'Date unavailable'}',
                        ),
                        if (previews[phase]['credit'] case final String credit)
                          Text(credit),
                      ],
                    ),
                  ),
                ),
            ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Close'),
          ),
        ],
      ),
    );
  }

  void beginRouteSelection() {
    if (runId == null || result == null || routeLoading) return;
    setState(() {
      choosingRoute = true;
      routeOrigin = null;
      routeDestination = null;
      routeLine = [];
      routeInfo = null;
      routeProblem = null;
    });
  }

  void cancelRouteSelection() {
    setState(() {
      choosingRoute = false;
      routeLoading = false;
      routeOrigin = null;
      routeDestination = null;
      routeLine = [];
      routeInfo = null;
      routeProblem = null;
    });
  }

  Future<void> chooseRoutePoint(LatLng position) async {
    if (routeOrigin == null) {
      setState(() {
        routeOrigin = position;
        routeProblem = null;
      });
      return;
    }

    final id = runId;
    if (id == null) return;
    final origin = routeOrigin!;
    setState(() {
      routeDestination = position;
      choosingRoute = false;
      routeLoading = true;
      routeProblem = null;
      routeLine = [];
      routeInfo = null;
    });
    try {
      final response = await request(
        '/admin/assessments/$id/route',
        data: {
          'origin': [origin.longitude, origin.latitude],
          'destination': [position.longitude, position.latitude],
        },
      );
      if (!mounted || id != runId) return;
      if (response['status'] != 'SUCCESS') {
        throw Exception(response['reason'] ?? 'No safe route exists.');
      }
      final geometry = response['geometry'] as Json;
      setState(() {
        routeInfo = response;
        routeLine = points(geometry['coordinates']);
        routeLoading = false;
      });
    } catch (error) {
      if (!mounted || id != runId) return;
      setState(() {
        routeProblem = 'Unable to calculate a safe route. $error';
        routeLoading = false;
      });
    }
  }

  String? displayDamageClass(Json properties) {
    if (properties['model_damage_class'] == 'unclassified' ||
        properties['damage_class'] == 'unclassified') {
      if (result?['event_time_utc'] != null) return 'unclassified';
      return treatUnclassifiedAsDamaged ? 'damaged' : 'unclassified';
    }
    return properties['damage_class'] as String?;
  }

  Color color(Json properties) {
    return switch (properties['kind']) {
      'severity' => switch ('${properties['severity_zone']}'.toUpperCase()) {
        'CRITICAL' => const Color(0xffb91c46),
        'HIGH' => const Color(0xffed5834),
        'MEDIUM' || 'MODERATE' => Colors.amber.shade800,
        'LOW' => const Color(0xff779b19),
        _ => const Color(0xff14958a),
      },
      'damage' => switch (displayDamageClass(properties)) {
        'intact' || 'no-damage' => Colors.teal,
        'unclassified' => const Color(0xff9ca3af),
        _ => const Color(0xffef355e),
      },
      'debris' => const Color(0xfff77912),
      'facility' => const Color(0xff684ce7),
      'road' when properties['is_blocked'] == true => Colors.red.shade900,
      'road' when properties['damage_proximity'] == true => Colors.redAccent,
      _ => Colors.blueGrey,
    };
  }

  bool containsPoint(List<LatLng> ring, LatLng point) {
    var inside = false;
    for (
      var i = 0, previous = ring.length - 1;
      i < ring.length;
      previous = i++
    ) {
      final a = ring[previous], b = ring[i];
      if ((a.latitude > point.latitude) == (b.latitude > point.latitude)) {
        continue;
      }
      final crossing =
          a.longitude +
          (b.longitude - a.longitude) *
              (point.latitude - a.latitude) /
              (b.latitude - a.latitude);
      if (point.longitude < crossing) inside = !inside;
    }
    return inside;
  }

  void selectFeature(Json? properties) {
    setState(() => selection = properties);
  }

  void inspectPoint(LatLng position, List<Polygon<Json>> polygons) {
    final matches = polygons.reversed.where(
      (polygon) =>
          polygon.hitValue != null &&
          containsPoint(polygon.points, position) &&
          !(polygon.holePointsList ?? []).any(
            (ring) => containsPoint(ring, position),
          ),
    );
    final selected = matches.firstOrNull?.hitValue;
    final cell = matches
        .where((polygon) => polygon.hitValue?['kind'] == 'severity')
        .firstOrNull
        ?.hitValue;
    selectFeature(cell ?? selected);
  }

  String facilityName(Json properties) {
    final name = properties['name'];
    if (name is String && name.trim().isNotEmpty) return name;
    if (properties['power'] == 'substation') return 'Electrical substation';
    return properties['facility_type']?.toString() ?? 'Essential facility';
  }

  Widget featureDetails(Json properties) {
    final kind = properties['kind'];
    final cell = properties['cell'] as Json?;
    final details = cell ?? properties;
    final title = kind == 'facility'
        ? facilityName(properties)
        : kind == 'severity'
        ? '${properties['severity_zone']} severity'
        : layerNames[kind] ?? 'Map feature';
    return Card(
      color: const Color(0xffeef0ff),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(title, style: Theme.of(context).textTheme.titleMedium),
            if (kind == 'facility')
              Text(
                properties['facility_type']?.toString() ?? 'Essential facility',
              ),
            if (kind == 'road')
              Text(
                properties['is_blocked'] == true
                    ? 'Modelled restriction'
                    : properties['damage_proximity'] == true
                    ? 'Caution near damaged buildings'
                    : 'No modelled restriction',
              ),
            if (properties['damage_class'] != null)
              Text(
                'Damage class: ${properties['model_damage_class'] ?? properties['damage_class']}',
              ),
            if (properties['scatter_radius_m'] case final num radius)
              Text('Estimated debris radius • ${radius.round()} m'),
            if (details['severity_score'] != null) ...[
              Text('Zone score • ${details['severity_score']}'),
              Text(
                'Road access • ${details['isolation_status'] ?? 'Unavailable'}',
              ),
              Text('Buildings in cell • ${details['total_buildings'] ?? 0}'),
              if (details['damaged_building_count'] != null)
                Text("Damaged buildings: ${details['damaged_building_count']}"),
              const SizedBox(height: 8),
              const Text(
                'Building damage sets the score. Restricted road access and damage overlapping essential facilities can raise it.',
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget mapPanel() {
    final polygons = <Polygon<Json>>[
      Polygon(
        points: corners,
        color: Colors.transparent,
        borderStrokeWidth: 2,
        borderColor: Colors.indigo,
      ),
    ];
    final halos = <Polygon<Json>>[];
    final lines = <Polyline>[];
    final markers = <Marker>[];
    final features = (result?['features'] as List? ?? []).cast<Json>();
    for (final kind in ['severity', 'debris', 'damage', 'road', 'facility']) {
      if (!layers.contains(kind)) continue;
      for (final feature in features) {
        final properties = feature['properties'] as Json;
        if (properties['kind'] != kind) continue;
        final geometry = feature['geometry'] as Json?;
        if (geometry == null) continue;
        final coordinates = geometry['coordinates'];
        final ink = color(properties);
        switch (geometry['type']) {
          case 'Polygon':
          case 'MultiPolygon':
            final parts = geometry['type'] == 'Polygon'
                ? [coordinates]
                : coordinates as List;
            for (final part in parts) {
              final rings = part as List;
              if (rings.isEmpty) continue;
              final outline = points(rings.first);
              final holes = rings.skip(1).map(points).toList();
              final emphasized =
                  (kind == 'damage' &&
                  !{
                    'intact',
                    'no-damage',
                    'unclassified',
                  }.contains(displayDamageClass(properties)));
              if (emphasized) {
                halos.add(
                  Polygon<Json>(
                    points: outline,
                    holePointsList: holes,
                    color: Colors.transparent,
                    borderColor: ink.withValues(alpha: .25),
                    borderStrokeWidth: 9,
                  ),
                );
              }
              final selectedCell = selection?['cell'] as Json?;
              final active =
                  kind == 'severity' &&
                  selectedCell != null &&
                  selectedCell['grid_cell_id'] == properties['grid_cell_id'];
              polygons.add(
                Polygon<Json>(
                  points: outline,
                  holePointsList: holes,
                  hitValue: properties,
                  borderStrokeWidth: active
                      ? 3
                      : emphasized
                      ? 2
                      : 1,
                  borderColor: active ? const Color(0xff201a55) : ink,
                  color: ink.withValues(
                    alpha: kind == 'damage'
                        ? .82
                        : active
                        ? .35
                        : .16,
                  ),
                ),
              );
            }
          case 'LineString':
          case 'MultiLineString':
            final parts = geometry['type'] == 'LineString'
                ? [coordinates]
                : coordinates as List;
            for (final line in parts) {
              lines.add(
                Polyline(
                  points: points(line),
                  color: ink,
                  strokeWidth: 2,
                  pattern: properties['damage_proximity'] == true
                      ? StrokePattern.dashed(segments: const [6, 4])
                      : const StrokePattern.solid(),
                ),
              );
            }
          case 'Point':
          case 'MultiPoint':
            final parts = geometry['type'] == 'Point'
                ? [coordinates]
                : coordinates as List;
            for (final location in parts) {
              markers.add(
                Marker(
                  point: point(location),
                  child: IconButton(
                    tooltip: facilityName(properties),
                    icon: Icon(Icons.place, color: ink),
                    onPressed: () => selectFeature(properties),
                  ),
                ),
              );
            }
        }
      }
    }
    return Stack(
      children: [
        FlutterMap(
          mapController: map,
          options: MapOptions(
            initialCenter: midpoint,
            initialZoom: 13,
            onMapReady: () {
              ready = true;
              fit();
            },
            onTap: (_, p) {
              if (picking) {
                tapMap(p);
              } else if (choosingRoute) {
                unawaited(chooseRoutePoint(p));
              } else {
                inspectPoint(p, polygons);
              }
            },
          ),
          children: [
            TileLayer(
              key: ValueKey(satellite),
              urlTemplate: satellite
                  ? 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
                  : 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
              userAgentPackageName: 'edu.disaster.response_demo',
            ),
            IgnorePointer(
              child: PolygonLayer<Json>(polygons: [...halos, ...polygons]),
            ),
            PolylineLayer(
              polylines: [
                ...lines,
                if (routeLine.length > 1)
                  Polyline(
                    points: routeLine,
                    color: const Color(0xff3d24d8),
                    strokeWidth: 6,
                  ),
              ],
            ),
            MarkerLayer(
              markers: [
                ...markers,
                if (routeOrigin != null)
                  Marker(
                    point: routeOrigin!,
                    child: const Icon(Icons.trip_origin, color: Colors.green),
                  ),
                if (routeDestination != null)
                  Marker(
                    point: routeDestination!,
                    child: const Icon(Icons.flag, color: Color(0xff3d24d8)),
                  ),
                if (corner != null)
                  Marker(
                    point: corner!,
                    child: const Icon(Icons.place, color: Colors.indigo),
                  ),
              ],
            ),
          ],
        ),
        Positioned(
          top: 12,
          left: 12,
          child: Chip(
            label: Text(
              choosingRoute
                  ? routeOrigin == null
                        ? 'Tap the route start'
                        : 'Tap the route destination'
                  : picking
                  ? (corner == null
                        ? 'Tap the first corner'
                        : 'Tap the opposite corner')
                  : result == null
                  ? 'Selected assessment area'
                  : viewingSaved
                  ? 'Saved assessment result'
                  : 'Assessment result',
            ),
          ),
        ),
        if (result != null)
          Positioned(
            left: 12,
            bottom: 32,
            child: Card(
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 12,
                  vertical: 8,
                ),
                child: Text(
                  layers.contains('severity')
                      ? 'Severity • tap a cell for details'
                      : 'Assessment layers',
                ),
              ),
            ),
          ),
        Positioned(
          left: 8,
          bottom: 8,
          right: 8,
          child: ColoredBox(
            color: Colors.white,
            child: Text(
              satellite
                  ? 'Basemap imagery: Esri, Maxar, Earthstar Geographics, GIS User Community'
                  : '© OpenStreetMap contributors',
              style: const TextStyle(fontSize: 11),
            ),
          ),
        ),
      ],
    );
  }

  Widget dateField(int index, String label) => TextFormField(
    controller: dates[index],
    enabled: !running,
    decoration: InputDecoration(
      labelText: label,
      hintText: 'YYYY-MM-DD',
      suffixIcon: IconButton(
        icon: const Icon(Icons.calendar_today, size: 18),
        onPressed: running
            ? null
            : () async {
                final today = DateTime.now();
                final parsed = DateTime.tryParse(dates[index].text);
                final first = DateTime(2015);
                final initial =
                    parsed != null &&
                        !parsed.isBefore(first) &&
                        !parsed.isAfter(today)
                    ? parsed
                    : today;
                final date = await showDatePicker(
                  context: context,
                  initialDate: initial,
                  firstDate: DateTime(2015),
                  lastDate: today,
                );
                if (mounted && date != null) {
                  dates[index].text = date.toIso8601String().split('T').first;
                }
              },
      ),
    ),
    validator: (value) {
      final text = value ?? '';
      final date = DateTime.tryParse(text);
      return date != null && date.toIso8601String().split('T').first == text
          ? null
          : 'Use YYYY-MM-DD';
    },
  );

  Widget sidebar() {
    final opticalPreviews = result?['optical_previews'];
    if (selection case final Json selected) {
      return ListView(
        key: const PageStorageKey('feature-report'),
        padding: const EdgeInsets.all(20),
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Map report',
                style: Theme.of(context).textTheme.headlineSmall,
              ),
              IconButton(
                tooltip: 'Back to assessment',
                onPressed: () => selectFeature(null),
                icon: const Icon(Icons.close),
              ),
            ],
          ),
          featureDetails(selected),
          const Divider(height: 28),
          resultSummary(),
        ],
      );
    }
    final features = (result?['features'] as List? ?? []).cast<Json>();
    final damageFeatures = features
        .where((feature) => feature['properties']['kind'] == 'damage')
        .toList();
    final legacyFootprintResult =
        damageFeatures.isNotEmpty &&
        damageFeatures.every(
          (feature) =>
              !(feature['properties'] as Json).containsKey('footprint'),
        );
    return Form(
      key: form,
      child: ListView(
        controller: detailsScroll,
        padding: const EdgeInsets.all(20),
        children: [
          Text(
            'Assess a past disaster',
            style: Theme.of(context).textTheme.headlineSmall?.copyWith(
              fontFamily: 'Georgia',
              fontWeight: FontWeight.w700,
              color: const Color(0xff201a55),
            ),
          ),
          const SizedBox(height: 12),
          DropdownButtonFormField<int>(
            initialValue: eventIndex,
            isExpanded: true,
            items: [
              for (var i = 0; i < events.length; i++)
                DropdownMenuItem(value: i, child: Text(events[i].$1)),
            ],
            onChanged: running
                ? null
                : (i) {
                    if (i != null) chooseEvent(i);
                  },
            decoration: const InputDecoration(labelText: 'Past disaster'),
          ),
          Text(events[eventIndex].$2),
          const SizedBox(height: 12),
          const Text(
            'Analysis area',
            style: TextStyle(fontWeight: FontWeight.bold),
          ),
          const Text(
            'The outlined area determines which imagery is fetched and where damage is assessed.',
          ),
          Wrap(
            spacing: 8,
            children: [
              OutlinedButton.icon(
                icon: const Icon(Icons.crop_free),
                onPressed: running
                    ? null
                    : () => setState(() {
                        picking = !picking;
                        corner = null;
                      }),
                label: Text(
                  picking ? 'Cancel selection' : 'Select region on map',
                ),
              ),
              TextButton(
                onPressed: running ? null : () => chooseEvent(eventIndex),
                child: const Text('Reset preset'),
              ),
            ],
          ),
          const SizedBox(height: 10),
          const Text(
            'Before and after imagery',
            style: TextStyle(fontWeight: FontWeight.bold),
          ),
          const Text(
            'Suggested windows. Imagery still needs to pass coverage and cloud checks.',
          ),
          const SizedBox(height: 8),
          dateField(0, 'Before start'),
          dateField(1, 'Before end'),
          dateField(2, 'After start'),
          dateField(3, 'After end'),
          CheckboxListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Full-grid fallback for standard runs'),
            subtitle: const Text(
              'Fill masked inputs for inference. Exclude those pixels from building counts.',
            ),
            value: fullGrid,
            onChanged: running
                ? null
                : (value) => setState(() => fullGrid = value ?? false),
          ),
          const SizedBox(height: 16),
          FilledButton.icon(
            onPressed: running || picking ? null : () => start(),
            icon: const Icon(Icons.play_arrow),
            label: const Text('Run assessment'),
          ),
          OutlinedButton.icon(
            onPressed: running || picking ? null : () => start(savedOnly: true),
            icon: const Icon(Icons.folder_open),
            label: const Text('Open saved result'),
          ),
          const Divider(),
          Text(
            'Live Disaster Assessment',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          TextField(
            controller: occurred,
            enabled: !running,
            decoration: InputDecoration(
              labelText: 'Device time (${DateTime.now().timeZoneName})',
              hintText: 'YYYY-MM-DD HH:mm',
            ),
            onChanged: (_) => liveRetry?.cancel(),
          ),
          TextField(
            controller: liveType,
            enabled: !running,
            decoration: const InputDecoration(labelText: 'Disaster type'),
            onChanged: (_) => liveRetry?.cancel(),
          ),
          const Text(
            'Automatic dates for the selected area. Only captures after the event qualify. Optical-only previews are unvalidated.',
          ),
          CheckboxListTile(
            contentPadding: EdgeInsets.zero,
            value: monitor,
            title: const Text(
              'Retry every 30 minutes while waiting with this screen open',
            ),
            onChanged: running
                ? null
                : (value) => setState(() {
                    monitor = value ?? false;
                    liveRetry?.cancel();
                  }),
          ),
          OutlinedButton.icon(
            onPressed: running || picking ? null : () => start(live: true),
            icon: const Icon(Icons.satellite_alt),
            label: const Text('Run live assessment'),
          ),
          TextButton(
            onPressed: running || picking
                ? null
                : () => start(savedOnly: true, live: true),
            child: const Text('Open saved live result'),
          ),
          const Text(
            'Leave the time blank to open the latest saved live result for this area and type.',
          ),
          TextButton(
            onPressed: running || picking
                ? null
                : () => start(savedOnly: true, recent: true),
            child: const Text('Open older optical preview'),
          ),
          if (opticalPreviews case final Json previews when previews.isNotEmpty)
            Wrap(
              spacing: 8,
              children: [
                if (previews.containsKey('before'))
                  OutlinedButton(
                    onPressed: () => showOptical(previews, ['before']),
                    child: const Text('Before'),
                  ),
                if (previews.containsKey('after'))
                  OutlinedButton(
                    onPressed: () => showOptical(previews, ['after']),
                    child: const Text('After'),
                  ),
                if (previews.length == 2)
                  OutlinedButton(
                    onPressed: () => showOptical(previews, ['before', 'after']),
                    child: const Text('Compare'),
                  ),
              ],
            ),
          if (status != null) ...[
            const SizedBox(height: 12),
            if (running) const LinearProgressIndicator(),
            const SizedBox(height: 8),
            Text(
              status!['state'] == 'waiting'
                  ? 'Waiting for verified imagery'
                  : stages[(status!['step'] as int).clamp(
                      0,
                      stages.length - 1,
                    )],
              style: const TextStyle(fontWeight: FontWeight.bold),
            ),
            Text(
              '${status!['message']}',
              style: TextStyle(
                color: status!['state'] == 'failed'
                    ? Colors.red.shade800
                    : null,
              ),
            ),
            if (status!['optical_retry'] == true && runId != null)
              OutlinedButton(
                onPressed: running
                    ? null
                    : () => start(recent: true, retryId: runId),
                child: const Text(
                  'Run optical only for this failed assessment (experimental)',
                ),
              ),
            if (status!['state'] == 'failed' && runId != null)
              SelectableText('Run ID $runId'),
          ],
          if (problem != null)
            Text(problem!, style: TextStyle(color: Colors.red.shade800)),
          if (result != null) ...[
            const Divider(height: 28),
            resultSummary(),
            const SizedBox(height: 16),
            Text(
              'Result layers',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            if (result!['event_time_utc'] != null)
              const Text(
                'Live assessment: grey buildings are unclassified and excluded from damage and road risk calculations.',
              )
            else
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text('Show unclassified as damaged'),
                subtitle: Text(
                  result?['assumed_damaged_count'] != null
                      ? 'Color only. Calculations always count unclassified buildings as damaged.'
                      : 'Color only. Saved calculations stay unchanged.',
                ),
                value: treatUnclassifiedAsDamaged,
                onChanged: (value) =>
                    setState(() => treatUnclassifiedAsDamaged = value),
              ),
            if (result!['routing_unavailable'] == null &&
                (result!['features'] as List).any(
                  (feature) => feature['properties']['kind'] == 'road',
                ))
              OutlinedButton.icon(
                onPressed: routeLoading
                    ? null
                    : choosingRoute
                    ? cancelRouteSelection
                    : beginRouteSelection,
                icon: Icon(choosingRoute ? Icons.close : Icons.alt_route),
                label: Text(
                  choosingRoute ? 'Cancel route selection' : 'Plan safe route',
                ),
              ),
            if (routeLoading) const LinearProgressIndicator(),
            if (routeInfo case final Json info)
              Text(
                'Safe route • ${(info['distance_m'] as num).round()} m • '
                '${info['road_segments']} road segments',
              ),
            if (routeProblem != null)
              Text(routeProblem!, style: TextStyle(color: Colors.red.shade800)),
            Wrap(
              spacing: 6,
              children: [
                for (final item in layerNames.entries.where(
                  (entry) => (result!['features'] as List).any(
                    (feature) => feature['properties']['kind'] == entry.key,
                  ),
                ))
                  FilterChip(
                    label: Text(item.value),
                    selected: layers.contains(item.key),
                    onSelected: (value) => setState(() {
                      if (value) {
                        layers.add(item.key);
                      } else {
                        layers.remove(item.key);
                      }
                      selection = null;
                    }),
                  ),
              ],
            ),
            if ((result!['summary'] as Json?)?.isEmpty ?? true)
              const Text(
                'Damage predictions are available. Severity is unavailable for this result.',
              ),
            for (final note in result!['notes'] as List? ?? [])
              if (!note.toString().toLowerCase().contains('population'))
                Text('$note'),
            if (legacyFootprintResult)
              const Text(
                'This saved map predates building-footprint alignment. Run a fresh assessment to apply the updated footprint resolver.',
              ),
          ],
        ],
      ),
    );
  }

  Widget resultSummary() {
    if (result?['experimental'] == true) {
      return const Text(
        'UNVALIDATED EXPERIMENTAL PREVIEW - Synthetic SAR. Do not use for severity decisions or triage.',
        style: TextStyle(color: Colors.deepOrange, fontWeight: FontWeight.bold),
      );
    }
    final summary = result?['summary'] as Json?;
    if (summary == null || summary.isEmpty) return const SizedBox.shrink();
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          'Assessment totals',
          style: Theme.of(context).textTheme.titleMedium,
        ),
        Wrap(
          spacing: 8,
          runSpacing: 4,
          children: [
            for (final (label, key) in [
              ('Peak severity', 'peak_severity'),
              ('Damaged buildings', 'damaged_structures_count'),
              if (result?['event_time_utc'] == null)
                ('Of which assumed damaged', 'assumed_damaged_count'),
              ('Intact buildings', 'intact_structures_count'),
              ('Restricted roads', 'blocked_road_segments'),
              ('Caution links', 'caution_road_segments'),
              ('Debris zones', 'debris_scatter_zones_generated'),
              ('Essential facilities', 'essential_facilities_count'),
              (
                'Facilities overlapping damage',
                'essential_facilities_with_damage_overlap',
              ),
              ('Critical zones', 'critical_severity_zones'),
              ('High zones', 'high_severity_zones'),
              ('Medium zones', 'moderate_severity_zones'),
              ('Low zones', 'low_severity_zones'),
              ('Minimal zones', 'minimal_severity_zones'),
            ])
              if (summary[key] != null)
                Chip(label: Text('$label: ${summary[key]}')),
          ],
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) => Theme(
    data: ThemeData(
      colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xff5141c7)),
      useMaterial3: true,
      textTheme: const TextTheme(
        headlineSmall: TextStyle(
          fontFamily: 'Georgia',
          fontFamilyFallback: ['Times New Roman', 'serif'],
        ),
        titleLarge: TextStyle(
          fontFamily: 'Georgia',
          fontFamilyFallback: ['Times New Roman', 'serif'],
        ),
      ),
    ),
    child: Scaffold(
      appBar: AppBar(
        title: const Text('Disaster Assessment Studio'),
        actions: [
          IconButton(
            tooltip: 'Latest satellite imagery',
            onPressed: showLatestImagery,
            icon: const Icon(Icons.satellite_alt_outlined),
          ),
          TextButton.icon(
            onPressed: () => setState(() => satellite = !satellite),
            style: TextButton.styleFrom(foregroundColor: Colors.white),
            icon: Icon(
              satellite ? Icons.map_outlined : Icons.satellite_alt_outlined,
            ),
            label: Text(satellite ? 'Street map' : 'Satellite map'),
          ),
          const SizedBox(width: 12),
        ],
        backgroundColor: const Color(0xff201a55),
        foregroundColor: Colors.white,
      ),
      body: LayoutBuilder(
        builder: (context, size) => size.maxWidth >= 780
            ? Row(
                children: [
                  Expanded(child: mapPanel()),
                  SizedBox(width: 405, child: sidebar()),
                ],
              )
            : Column(
                children: [
                  Expanded(child: mapPanel()),
                  Expanded(child: sidebar()),
                ],
              ),
      ),
    ),
  );
}
