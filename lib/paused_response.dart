import 'dart:async';
import 'dart:convert';

import 'package:material_ui/material_ui.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:http/http.dart' as http;
import 'package:latlong2/latlong.dart';

import 'administrator.dart';

const navy = Color(0xff132b3b);
const teal = Color(0xff007d79);
const red = Color(0xffb0373b);
const api = String.fromEnvironment(
  'API_BASE_URL',
  defaultValue: 'http://127.0.0.1:8090',
);
typedef Data = Map<String, dynamic>;

class Workspace extends StatefulWidget {
  const Workspace({super.key, this.startAsRescuer = false});

  final bool startAsRescuer;

  @override
  State<Workspace> createState() => _WorkspaceState();
}

class _WorkspaceState extends State<Workspace> {
  final map = MapController();
  Data state = {};
  Data? selected;
  List<LatLng> route = [];
  LatLng center = const LatLng(26.1800, 90.6220);
  LatLng? userPin;
  LatLng? routeDestination;
  LatLng? routeOrigin;
  String? routeStatus;
  String? firstRouteRoad;
  int routeVersion = 0;
  bool zones = true;
  bool debris = true;
  bool buildings = true;
  bool roads = true;
  bool busy = false;
  bool refreshing = false;
  String? rescuerCode;
  String? failure;
  String? sosStatus;
  int? sosId;
  Timer? timer;

  bool get rescuer => rescuerCode != null;
  String get area => '26.1800,90.6220';
  LatLng get origin => userPin ?? center;

  List<Data> rows(dynamic value) => (value as List? ?? []).cast<Data>();
  LatLng point(dynamic pair) =>
      LatLng((pair[1] as num).toDouble(), (pair[0] as num).toDouble());
  List<LatLng> points(dynamic list) =>
      (list as List? ?? []).map(point).toList();
  List<double> coords(LatLng p) => [p.longitude, p.latitude];

  @override
  void initState() {
    super.initState();
    rescuerCode = widget.startAsRescuer
        ? const String.fromEnvironment(
            'RESPONSE_RESCUER_CODE',
            defaultValue: 'demo-rescuer',
          )
        : null;
    userPin = rescuer ? const LatLng(26.181, 90.624) : center;
    unawaited(refresh());
    timer = Timer.periodic(const Duration(seconds: 4), (_) => refresh());
  }

  @override
  void dispose() {
    timer?.cancel();
    map.dispose();
    super.dispose();
  }

  Future<Data> request(String path, {Data? body}) async {
    final uri = Uri.parse('$api/$path');
    final headers = {
      if (body != null) 'Content-Type': 'application/json',
      'X-Rescuer-Code': ?rescuerCode,
    };
    final response =
        await (body == null
                ? http.get(uri, headers: headers)
                : http.post(
                    uri,
                    headers: headers,
                    body: jsonEncode({'area': area, 'demo': true, ...body}),
                  ))
            .timeout(const Duration(seconds: 20));
    final result = jsonDecode(response.body) as Data;
    if (response.statusCode >= 400) {
      throw Exception(result['error'] ?? 'Request failed');
    }
    return result;
  }

  Future<void> refresh() async {
    if (refreshing) return;
    refreshing = true;
    final scope = area;
    final role = rescuerCode;
    try {
      final next = await request('state?area=$scope&demo=true');
      final id = sosId;
      final status = id == null || role != null
          ? null
          : await request('sos-status', body: {'id': id, 'area': scope});
      if (!mounted || scope != area || role != rescuerCode) return;
      Set<dynamic> confirmed(Data snapshot) =>
          rows(snapshot['roads'])
              .where((r) => r['status'] == 'confirmed')
              .map((r) => r['id'])
              .toSet();
      final previous = confirmed(state);
      final current = confirmed(next);
      final changed =
          previous.length != current.length || !previous.containsAll(current);
      setState(() {
        state = next;
        if (changed && routeOrigin != null) {
          route = [];
          routeStatus = 'Road closures changed. Recalculating…';
        }
        if (id == sosId && status != null) sosStatus = status['status'];
        failure = null;
      });
      if (changed && routeOrigin != null) await updateRoute();
    } catch (_) {
      if (mounted) {
        setState(() => failure = 'Shared map unavailable. Retrying…');
      }
    } finally {
      refreshing = false;
    }
  }

  Future<void> perform(Future<void> Function() action) async {
    if (busy) return;
    setState(() => busy = true);
    try {
      await action();
      await refresh();
    } catch (error) {
      message(error.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  void message(String text) {
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text)));
    }
  }

  Future<void> sendSos() async {
    var note = '';
    final send = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Send an SOS?'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              'Pin at ${origin.latitude.toStringAsFixed(5)}, ${origin.longitude.toStringAsFixed(5)}',
            ),
            const SizedBox(height: 12),
            TextField(
              maxLength: 300,
              decoration: const InputDecoration(
                labelText: 'What help do you need?',
              ),
              onChanged: (text) => note = text,
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Send SOS'),
          ),
        ],
      ),
    );
    if (send != true || !mounted) return;
    await perform(() async {
      final response = await request(
        'sos',
        body: {'origin': coords(origin), 'note': note},
      );
      if (mounted) {
        setState(() {
          sosId = response['id'];
          sosStatus = response['status'];
        });
      }
    });
  }

  void findFacilities() => setState(() => selected = {'kind': 'facility-list'});

  Future<void> calculate([LatLng? destination, LatLng? start]) =>
      perform(() async {
        routeOrigin = start ?? origin;
        routeDestination = destination;
        await updateRoute();
      });

  Future<void> updateRoute() async {
    final start = routeOrigin;
    if (start == null) return;
    final version = ++routeVersion;
    final destination = routeDestination;
    final response = await request(
      'route',
      body: {
        'origin': coords(start),
        if (destination != null) 'destination': coords(destination),
      },
    );
    if (!mounted || version != routeVersion) return;
    setState(() {
      route = points(response['points']);
      firstRouteRoad = (response['roads'] as List?)?.firstOrNull as String?;
      routeStatus = response['reachable'] == true
          ? '${destination == null ? 'Medical handoff' : 'Victim pickup'} · ${response['distance_m']} m by road'
          : 'No reachable route around the active closures.';
    });
  }

  void showFirstAid() =>
      showDialog<void>(context: context, builder: (_) => const FirstAid());

  Color zoneColor(String? zone) => switch (zone) {
    'CRITICAL' => red,
    'HIGH' => const Color(0xffe16d35),
    'MEDIUM' => const Color(0xffcf9826),
    'LOW' => teal,
    _ => Colors.blueGrey,
  };

  Widget mapView() {
    final features = rows(state['layers']);
    final shown = [
      ...features.where((f) => f['kind'] == 'zone' && zones),
      ...features.where((f) => f['kind'] == 'building' && buildings),
      ...features.where((f) => f['kind'] == 'infrastructure'),
      ...features.where((f) => f['kind'] == 'debris' && debris),
    ];
    final ordered = [
      ...shown.where((f) => f['kind'] == 'zone'),
      ...shown.where((f) => f['kind'] == 'debris'),
      ...shown.where(
        (f) => f['kind'] == 'building' || f['kind'] == 'infrastructure',
      ),
    ];
    final hit = ValueNotifier<LayerHitResult<Data>?>(null);
    final roadHit = ValueNotifier<LayerHitResult<Data>?>(null);
    final facilities = rows(state['facilities']);
    return Stack(
      children: [
        FlutterMap(
          mapController: map,
          options: MapOptions(
            initialCenter: center,
            initialZoom: 16,
            minZoom: 2,
            maxZoom: 19,
            onTap: (_, p) {
              if (p.latitude < 26.174 ||
                  p.latitude > 26.188 ||
                  p.longitude < 90.615 ||
                  p.longitude > 90.630) {
                return;
              }
              setState(() {
                userPin = p;
                selected = null;
                routeVersion++;
                routeOrigin = null;
                route = [];
                routeStatus = null;
                firstRouteRoad = null;
              });
            },
          ),
          children: [
            TileLayer(
              urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
              userAgentPackageName: 'edu.disaster.response_demo',
            ),
            GestureDetector(
              onTap: () {
                final values = hit.value?.hitValues;
                if (values != null && values.isNotEmpty) {
                  setState(() {
                    selected = values.first;
                    if (selected?['kind'] == 'building') {
                      selected = {
                        ...selected!,
                        'zoneDetail': values
                            .where((v) => v['kind'] == 'zone')
                            .firstOrNull,
                      };
                    }
                  });
                }
              },
              child: PolygonLayer<Data>(
                hitNotifier: hit,
                polygons: ordered.map((f) {
                  final color = f['kind'] == 'zone'
                      ? zoneColor(f['zone'])
                      : f['kind'] == 'infrastructure'
                      ? Colors.indigo
                      : f['kind'] == 'debris'
                      ? const Color(0xffe48427)
                      : f['damage'] == 'intact'
                      ? teal
                      : red;
                  return Polygon<Data>(
                    points: points(f['points']),
                    hitValue: f,
                    holePointsList: (f['holes'] as List?)?.map(points).toList(),
                    color: color.withValues(
                      alpha: f['kind'] == 'building' ? .72 : .22,
                    ),
                    borderColor: color,
                    borderStrokeWidth: 1.5,
                  );
                }).toList(),
              ),
            ),
            if (roads)
              GestureDetector(
                onTap: () {
                  final values = roadHit.value?.hitValues;
                  if (values != null && values.isNotEmpty) {
                    setState(
                      () => selected = {...values.first, 'kind': 'road'},
                    );
                  }
                },
                child: PolylineLayer<Data>(
                  hitNotifier: roadHit,
                  minimumHitbox: 12,
                  polylines: [
                    for (final road in rows(state['roads']))
                      Polyline<Data>(
                        points: points(road['points']),
                        hitValue: road,
                        strokeWidth: road['status'] == 'open' ? 3 : 6,
                        color: road['status'] == 'confirmed'
                            ? red
                            : road['status'] == 'estimated'
                            ? Colors.deepOrange
                            : road['status'] == 'pending'
                            ? Colors.amber.shade800
                            : navy.withValues(alpha: .65),
                      ),
                  ],
                ),
              ),
            if (route.length > 1)
              PolylineLayer(
                polylines: [
                  Polyline(
                    points: route,
                    color: const Color(0xff135cda),
                    strokeWidth: 6,
                  ),
                ],
              ),
            MarkerLayer(
              markers: [
                Marker(
                  point: origin,
                  child: const Icon(
                    Icons.my_location,
                    color: Color(0xff135cda),
                    size: 27,
                  ),
                ),
                for (final facility in facilities)
                  Marker(
                    point: point(facility['point']),
                    child: IconButton(
                      tooltip: facility['name'],
                      color: teal,
                      icon: const Icon(Icons.local_hospital),
                      onPressed: () => setState(
                        () => selected = {...facility, 'kind': 'facility'},
                      ),
                    ),
                  ),
                if (rescuer)
                  for (final sos in rows(state['sos']))
                    Marker(
                      point: point([sos['lon'], sos['lat']]),
                      child: IconButton(
                        tooltip: 'SOS ${sos['id']}',
                        color: red,
                        icon: const Icon(Icons.sos),
                        onPressed: () =>
                            setState(() => selected = {...sos, 'kind': 'sos'}),
                      ),
                    ),
              ],
            ),
          ],
        ),
        Positioned(
          top: 12,
          left: 12,
          child: Chip(
            avatar: Icon(Icons.science_outlined, size: 17),
            label: const Text('Goalpara response exercise'),
          ),
        ),
        Positioned(
          bottom: 8,
          right: 10,
          child: DecoratedBox(
            decoration: BoxDecoration(
              color: Colors.white.withValues(alpha: .9),
              borderRadius: BorderRadius.circular(4),
            ),
            child: const Padding(
              padding: EdgeInsets.all(4),
              child: SelectableText(
                '© OpenStreetMap contributors',
                style: TextStyle(fontSize: 11),
              ),
            ),
          ),
        ),
      ],
    );
  }

  String roadStatus(dynamic id) => rows(state['roads']).firstWhere(
    (road) => road['id'] == id,
    orElse: () => {'status': 'unavailable'},
  )['status'];

  Widget panel() {
    final current = selected;
    final data = current?['kind'] == 'sos'
        ? rows(state['sos'])
                  .where((s) => s['id'] == current!['id'])
                  .map((s) => {...s, 'kind': 'sos'})
                  .firstOrNull ??
              current
        : current;
    final facilities = rows(state['facilities']);
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text(
          rescuer ? 'Rescuer map' : 'Victim map',
          style: Theme.of(context).textTheme.headlineSmall
              ?.copyWith(fontWeight: FontWeight.w800),
        ),
        const SizedBox(height: 6),
        Text(
          failure ??
              (state.isEmpty
                  ? 'Connecting to shared map…'
                  : 'Goalpara, Assam · Shared map online'),
        ),
        const SizedBox(height: 8),
        const Text(
          'Saved damage and debris estimates. SOS and medical handoff are for the exercise.',
        ),
        const SizedBox(height: 8),
        const Text(
          'Orange: modeled restriction · Amber: pending report · Red: confirmed closure',
        ),
        const SizedBox(height: 8),
        if (routeStatus != null) Text(routeStatus!),
        if (!rescuer && route.isNotEmpty && firstRouteRoad != null)
          TextButton(
            onPressed: () {
              final road = rows(state['roads'])
                  .where((r) => r['id'] == firstRouteRoad)
                  .firstOrNull;
              if (road != null) {
                setState(() => selected = {...road, 'kind': 'road'});
              }
            },
            child: const Text('Inspect first segment of route'),
          ),
        Wrap(
          spacing: 8,
          children: [
            FilledButton.tonalIcon(
              onPressed: busy || state.isEmpty ? null : findFacilities,
              icon: const Icon(Icons.local_hospital_outlined),
              label: const Text('Medical point'),
            ),
            if (!rescuer)
              FilledButton.tonal(
                onPressed: busy || state.isEmpty ? null : () => calculate(),
                child: const Text('Route to medical handoff'),
              ),
          ],
        ),
        Wrap(
          spacing: 6,
          children: [
            FilterChip(
              label: const Text('Zones'),
              selected: zones,
              onSelected: (v) => setState(() => zones = v),
            ),
            FilterChip(
              label: const Text('AI damage'),
              selected: buildings,
              onSelected: (v) => setState(() => buildings = v),
            ),
            FilterChip(
              label: const Text('Debris'),
              selected: debris,
              onSelected: (v) => setState(() => debris = v),
            ),
            FilterChip(
              label: const Text('Roads'),
              selected: roads,
              onSelected: (v) => setState(() => roads = v),
            ),
          ],
        ),
        const Divider(height: 26),
        if (!rescuer) ...[
          FilledButton.icon(
            style: FilledButton.styleFrom(backgroundColor: red),
            onPressed: busy || state.isEmpty ? null : sendSos,
            icon: const Icon(Icons.sos),
            label: const Text('Send SOS'),
          ),
          if (sosStatus != null)
            Text(
              'SOS #$sosId · ${sosStatus == 'accepted' ? 'Accepted' : 'Sent'}',
            ),
          TextButton.icon(
            onPressed: showFirstAid,
            icon: const Icon(Icons.health_and_safety_outlined),
            label: const Text('First aid help'),
          ),
        ],
        if (data != null) ...[
          const SizedBox(height: 8),
          if (data['kind'] == 'zone') zoneDetails(data),
          if (data['kind'] == 'building') ...[
            Text(
              '${data['footprint'] == false ? 'Predicted damage patch' : 'Building damage'}'
              ' · ${data['damage'] ?? 'Unknown'}',
              style: const TextStyle(fontWeight: FontWeight.w700),
            ),
            if (data['zoneDetail'] is Data) zoneDetails(data['zoneDetail']),
          ],
          if (data['kind'] == 'debris') const Text('Estimated debris scatter'),
          if (data['kind'] == 'infrastructure')
            Text(
              data['name'] ??
                  (data['power'] == 'substation'
                      ? 'Mapped electrical substation'
                      : 'Mapped critical infrastructure'),
            ),
          if (data['kind'] == 'road') ...[
            Text('Road ${data['id']} · ${data['status']}'),
            if (!rescuer && roadStatus(data['id']) == 'open')
              OutlinedButton(
                onPressed: busy
                    ? null
                    : () => perform(() async {
                        await request('report', body: {'road': data['id']});
                        message('Road report sent for verification.');
                      }),
                child: const Text('Report blockage'),
              ),
          ],
          if (data['kind'] == 'facility-list') ...[
            const Text(
              'Nearby facilities',
              style: TextStyle(fontWeight: FontWeight.w700),
            ),
            if (facilities.isEmpty)
              const Text('No facilities returned in this search area.'),
            for (final facility in facilities.take(10))
              ListTile(
                contentPadding: EdgeInsets.zero,
                title: Text(facility['name']),
                subtitle: Text(facility['type']),
                onTap: () {
                  map.move(point(facility['point']), 15);
                  setState(() => selected = {...facility, 'kind': 'facility'});
                },
              ),
          ],
          if (data['kind'] == 'facility') ...[
            Text(data['name']),
            OutlinedButton(
              onPressed: busy ? null : () => calculate(),
              child: const Text('Route to this point'),
            ),
          ],
          if (data['kind'] == 'sos') ...[
            Text('SOS #${data['id']} · ${data['status']}'),
            if ((data['note'] as String).isNotEmpty) Text(data['note']),
            OutlinedButton(
              onPressed: busy
                  ? null
                  : () => calculate(point([data['lon'], data['lat']])),
              child: const Text('Route to victim'),
            ),
            if (rows(state['sos'])
                .any((s) => s['id'] == data['id'] && s['status'] == 'accepted'))
              OutlinedButton(
                onPressed: busy
                    ? null
                    : () => calculate(null, point([data['lon'], data['lat']])),
                child: const Text('Victim to medical handoff'),
              ),
          ],
        ],
        if (rescuer) ...[
          const SizedBox(height: 12),
          const Text(
            'SOS inbox',
            style: TextStyle(fontWeight: FontWeight.w800),
          ),
          if (rows(state['sos']).isEmpty)
            const Text('No requests at this map location.'),
          for (final sos in rows(state['sos']))
            ListTile(
              contentPadding: EdgeInsets.zero,
              title: Text('SOS #${sos['id']}'),
              subtitle: Text(sos['status']),
              onTap: () {
                map.move(point([sos['lon'], sos['lat']]), 16);
                setState(() => selected = {...sos, 'kind': 'sos'});
              },
              trailing: sos['status'] != 'sent'
                  ? null
                  : TextButton(
                      onPressed: busy
                          ? null
                          : () => perform(() async {
                              await request('accept', body: {'id': sos['id']});
                            }),
                      child: const Text('Accept'),
                    ),
            ),
          const Text(
            'Road reports',
            style: TextStyle(fontWeight: FontWeight.w800),
          ),
          if (rows(state['reports']).isEmpty)
            const Text('No road reports here.'),
          for (final report in rows(state['reports'])) ...[
            Text('Road ${report['road']} · ${report['status']}'),
            Wrap(
              spacing: 6,
              children: [
                if (report['status'] == 'pending') ...[
                  action(report, 'confirmed', 'Confirm closure'),
                  action(report, 'dismissed', 'Dismiss'),
                ],
                if (report['status'] == 'confirmed')
                  action(report, 'reopened', 'Reopen'),
              ],
            ),
          ],
        ],
      ],
    );
  }

  Widget action(Data report, String status, String title) => TextButton(
    onPressed: busy
        ? null
        : () => perform(() async {
            await request(
              'review',
              body: {'id': report['id'], 'status': status},
            );
          }),
    child: Text(title),
  );

  Widget zoneDetails(Data data) => Card(
    child: Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            '${data['zone']} impact',
            style: TextStyle(
              color: zoneColor(data['zone']),
              fontWeight: FontWeight.w800,
            ),
          ),
          if (data['total'] == 0)
            const Text('No predicted buildings in this cell.'),
          if (data['total'] is int && data['total'] > 0)
            Text(
              '${data['damaged']} of ${data['total']} predicted buildings damaged '
              '· ${(100 * data['damaged'] / data['total']).round()}%',
            ),
          if (rescuer && data['score'] != null)
            Text('Severity ${data['score']}/100'),
          if (rescuer && data['population'] != null)
            Text('Simulated population density · ${data['population']}/km²'),
          if (rescuer && data['isolation'] != null)
            Text('Simulated road isolation · ${data['isolation']}'),
          if (data['facility'] != null)
            Text('Critical facility · ${data['facility']}'),
        ],
      ),
    ),
  );

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(
      title: const Text(
        'Response Map',
        style: TextStyle(fontWeight: FontWeight.w800),
      ),
      foregroundColor: Colors.white,
      backgroundColor: navy,
      actions: [
        TextButton.icon(
          onPressed: () => Navigator.of(context).push(
            MaterialPageRoute<void>(
              builder: (_) => const Administrator(api: api),
            ),
          ),
          style: TextButton.styleFrom(foregroundColor: Colors.white),
          icon: const Icon(Icons.layers_outlined),
          label: const Text('Assessment Studio'),
        ),
        const SizedBox(width: 8),
      ],
    ),
    body: LayoutBuilder(
      builder: (context, size) => size.maxWidth >= 780
          ? Row(
              children: [
                Expanded(child: mapView()),
                SizedBox(width: 370, child: panel()),
              ],
            )
          : Column(
              children: [
                Expanded(child: mapView()),
                Expanded(child: panel()),
              ],
            ),
    ),
  );
}

class FirstAid extends StatefulWidget {
  const FirstAid({super.key});

  @override
  State<FirstAid> createState() => _FirstAidState();
}

class _FirstAidState extends State<FirstAid> {
  final input = TextEditingController();
  String? reply;

  @override
  void dispose() {
    input.dispose();
    super.dispose();
  }

  void answer(String value) {
    final question = value.trim().toLowerCase();
    if (question.isEmpty) return;
    final bleeding = RegExp(r'bleed|blood').hasMatch(question);
    final burn = RegExp(r'burn|scald').hasMatch(question);
    final urgent = RegExp(
      r'severe|heavy|unconscious|chok|can.t breathe|not breathing',
    ).hasMatch(question);
    const call = 'Call emergency services now and follow the dispatcher. ';
    final breathing = RegExp(
      r'unresponsive|unconscious|chok|can.t breathe|not breathing|cpr',
    ).hasMatch(question);
    final fracture = RegExp(r'fracture|broken|spine|head injury')
        .hasMatch(question);
    final guidanceForOtherInjuries = breathing
        ? ''
        : fracture
        ? 'Support the injured area in the position you found it. Avoid moving someone with a possible spinal injury unless they are in immediate danger. Seek medical care.'
        : 'Choose a topic below, or seek medical guidance for other injuries.';
    final guidance = switch ((bleeding, burn)) {
      (true, false) =>
        'Press firmly on the wound with clean gauze or cloth. '
            'For heavy bleeding, keep applying pressure while emergency help is called.',
      (false, true) =>
        'For a heat burn, cool it under cool running water. '
            'Avoid ice. Seek urgent help for a large or deep burn.',
      _ => guidanceForOtherInjuries,
    };
    setState(() {
      reply = breathing ? call : (urgent ? call : '') + guidance;
      input.clear();
    });
  }

  @override
  Widget build(BuildContext context) => AlertDialog(
    title: const Text('First aid help'),
    content: SizedBox(
      width: 420,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'First aid guide. For a real emergency, call emergency services. The demo SOS stays in the exercise.',
          ),
          const SizedBox(height: 8),
          Wrap(
            spacing: 6,
            children: [
              for (final topic in [
                'Bleeding',
                'Burns',
                'Fracture',
                'Choking',
                'Unresponsive',
              ])
                ActionChip(label: Text(topic), onPressed: () => answer(topic)),
            ],
          ),
          TextField(
            controller: input,
            onSubmitted: answer,
            decoration: InputDecoration(
              labelText: 'What help are you looking for?',
              suffixIcon: IconButton(
                icon: const Icon(Icons.send),
                onPressed: () => answer(input.text),
              ),
            ),
          ),
          if (reply != null)
            Padding(
              padding: const EdgeInsets.only(top: 12),
              child: Text(reply!),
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
  );
}
