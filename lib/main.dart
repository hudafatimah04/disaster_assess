import 'package:material_ui/material_ui.dart';

import 'administrator.dart';

void main() => runApp(const ResponseApp());

const api = String.fromEnvironment(
  'API_BASE_URL',
  defaultValue: 'http://127.0.0.1:8090',
);

class ResponseApp extends StatelessWidget {
  const ResponseApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Disaster Assessment Studio',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
      useMaterial3: true,
      colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xff5141c7)),
      scaffoldBackgroundColor: const Color(0xfff0f3f4),
      cardTheme: const CardThemeData(elevation: 0, color: Colors.white),
    ),
    home: const Administrator(api: api),
  );
}
